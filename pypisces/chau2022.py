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


#: Name of the Chau et al. product in the pypisces data repository (pre-processed, one netCDF file).
REPO_FILE = "dataset_CO2_Chauetal2020.nc"
_FLUX_NAMES = ("fgco2", "co2flux", "co2_flux", "flux", "fgco2_mean", "air_sea_co2_flux", "Fco2", "FCO2")
_PCO2_NAMES = ("spco2", "pco2", "pCO2", "spco2_mean", "pco2_sw", "pCO2sw", "pco2sea")


def _repo_file():
    from .paths import obs_dir
    from .datarepo import repo_path
    return os.path.join(obs_dir(create=False), repo_path(REPO_FILE))


def _rename_products(ds):
    """fgco2 / spco2 names whatever the file calls them (names, standard_name, units)."""
    ren = {}
    have = set(ds.data_vars)
    for target, names, std, unit_key in (
            ("fgco2", _FLUX_NAMES, ("surface_downward_mole_flux_of_carbon_dioxide",
                                    "surface_downward_mass_flux_of_carbon_dioxide_expressed_as_carbon",
                                    "surface_upward_mole_flux_of_carbon_dioxide"), "m-2"),
            ("spco2", _PCO2_NAMES, ("surface_partial_pressure_of_carbon_dioxide_in_sea_water",), "atm")):
        if target in have:
            continue
        cand = [v for v in ds.data_vars if v in names or v.lower() in [n.lower() for n in names]]
        cand += [v for v in ds.data_vars if ds[v].attrs.get("standard_name") in std and v not in cand]
        if not cand:
            cand = [v for v in ds.data_vars if "uncert" not in v.lower() and "err" not in v.lower()
                    and unit_key in ds[v].attrs.get("units", "").replace(" ", "").replace("/m2", "m-2")]
        cand = [v for v in cand if v not in ren and "uncert" not in v.lower()]
        if cand:
            ren[cand[0]] = target
            if cand[0] + "_uncertainty" in ds.data_vars:
                ren[cand[0] + "_uncertainty"] = target + "_uncertainty"
    return ds.rename(ren)


def _to_product_units(ds, positive):
    """fgco2 in mol C m-2 yr-1 positive into the ocean, spco2 in µatm (from the units attributes)."""
    for v, kind in (("fgco2", "fgco2"), ("spco2", "spco2")):
        if v not in ds:
            continue
        u = ds[v].attrs.get("units", "")
        std = ds[v].attrs.get("standard_name", "")
        pos = positive
        if pos is None:
            pos = "out_of_ocean" if (kind == "fgco2" and ("upward" in std or "sea-to-air" in u.lower()
                                                           or ds[v].attrs.get("positive", "") in ("up", "upward")))\
                else "into_ocean"
        try:
            ds[v] = to_chau_units(ds[v], kind, units=u or None, positive=pos) if kind == "fgco2" else \
                to_chau_units(ds[v], kind, units=u or None)
        except ValueError as err:
            warnings.warn(f"{v}: {err}; values kept as they are", stacklevel=3)
    return ds


def _check_sign(fg):
    """Warn when a flux field gives a net global source (the sign is then probably sea-to-air positive)."""
    from .diagnostics import regular_area
    try:
        m = fg.mean([d for d in fg.dims if d not in ("lat", "lon")]) if fg.ndim > 2 else fg
        tot = float((m.fillna(0) * regular_area(m)).sum()) * MOLAR_MASS_C * 1e-12
    except Exception:  # pragma: no cover
        return None
    if tot < 0:
        warnings.warn(f"the CO2 flux of this file integrates to a net global SOURCE ({tot:.2f} PgC/yr) with the "
                      "into-the-ocean sign: its convention is probably sea-to-air positive; read it with "
                      "positive='out_of_ocean'", stacklevel=3)
    return tot


def open_chau2022(paths=None, variables=None, coarsen="auto", start=None, end=None, positive=None):
    """Read the Chau et al. surface pCO2 / air-sea CO2 flux product as one
    Dataset (``[time,] lat, lon``) with ``fgco2`` (mol C m-2 yr-1, positive
    into the ocean) and ``spco2`` (µatm) when present.

    ``paths``: default the pre-processed file of the pypisces data
    repository (``dataset_CO2_Chauetal2020.nc``, fetched by
    :func:`pypisces.download_observations`); else a file, a list of files or
    a folder, e.g. the Copernicus Marine files of the optional
    :func:`download_chau2022` (multi-year first, near-real-time months
    after). Variables are found by name (``fgco2``, ``flux``, ``co2flux``...;
    ``spco2``, ``pco2``...), ``standard_name`` or units, and converted from
    their ``units`` attribute; ``positive``: "into_ocean" or
    "out_of_ocean" to force the sign convention of the file (default: from
    the attributes, into the ocean otherwise; a warning is printed when the
    result is a net global source). ``coarsen``: "auto" averages the cells
    to about 1° (area-weighted; 0.25° -> 1°, 16 times lighter), an integer
    factor, or None."""
    if paths is None:
        rf = _repo_file()
        if os.path.isfile(rf):
            files = [rf]
        else:
            files = sorted(glob.glob(os.path.join(chau2022_dir(create=False), "*.nc")))
    elif isinstance(paths, (str, os.PathLike)) and os.path.isdir(paths):
        files = sorted(glob.glob(os.path.join(os.fspath(paths), "*.nc")))
    else:
        files = [os.fspath(p) for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths)]
    if not files:
        raise FileNotFoundError(f"no Chau et al. (2022) file: pp.download_observations() fetches {REPO_FILE} from the "
                                f"pypisces data repository into {os.path.dirname(_repo_file())}")
    files.sort(key=lambda f: (0 if "_my" in os.path.basename(f) else 1, f))   # multi-year first
    parts = []
    for f in files:
        d = _rename_products(_standardise(xr.open_dataset(f)))
        keep = [v for v in d.data_vars if (variables is None and (v.replace("_uncertainty", "") in VARIABLES))
                or (variables is not None and (v in variables or v.replace("_uncertainty", "") in variables))]
        parts.append(d[keep])
    if "time" in parts[0].dims:
        ds = xr.concat(parts, dim="time", data_vars="all", join="outer") if len(parts) > 1 else parts[0]
        ds = ds.sortby("time")
        ds = ds.isel(time=~ds.indexes["time"].duplicated(keep="first"))
        if start is not None or end is not None:
            ds = ds.sel(time=slice(start, end))
    else:
        ds = parts[0]
    ds = _to_product_units(ds, positive)
    for v in ds.data_vars:
        base = v.replace("_uncertainty", "")
        if base in VARIABLES:
            units, lname = VARIABLES[base]
            ds[v].attrs.update(units=units, long_name=lname + (" (1-sigma uncertainty)" if v != base else ""))
    if coarsen == "auto":
        res = float(abs(np.diff(ds["lat"].values[:2]))[0]) if ds.sizes["lat"] > 1 else 1.0
        coarsen = int(round(1.0 / res)) if res < 0.75 else None
    if coarsen and coarsen > 1:
        ds = xr.Dataset({v: _area_coarsen(ds[v], coarsen) for v in ds.data_vars}, attrs=ds.attrs)
    ds.attrs.update(title="Chau et al. (2022) CMEMS-LSCE-FFNN surface carbon", citation=CITATION, doi=DOI,
                    fgco2_sign="positive into the ocean", source_files=", ".join(os.path.basename(f) for f in files))
    if "fgco2" in ds:
        _check_sign(ds["fgco2"])
    return ds


# ------------------------------------------------------------ Takahashi et al. (2009)
TAKAHASHI_FILE = "CO2flux2018Takahashi2009.txt"
TAKAHASHI_CITATION = ("Takahashi, T. et al. (2009). Climatological mean and decadal change in surface ocean pCO2, and "
                      "net sea-air CO2 flux over the global oceans. Deep-Sea Res. II 56, 554-577, "
                      "doi:10.1016/j.dsr2.2008.12.009")


def open_takahashi2009(path=None, positive="into_ocean"):
    """Takahashi et al. (2009) climatological annual mean air-sea CO2 flux
    (LDEO, reference year 2000, 4° latitude x 5° longitude boxes; corrected
    version "c"), from the text file of the pypisces data repository
    (``CO2flux2018Takahashi2009.txt``: columns LAT, LON (east), DELTA_PCO2,
    PCO2_SW, AREA_MKM2, FLUXM2SW06, FLUXGMSW06, TFLUXSW06; gas transfer of
    Sweeney et al. 2007, "SW06").

    Returns a Dataset (``lat`` -76...80, ``lon`` -177.5...177.5, regular
    4 x 5° grid, NaN where there is no box) with ``fgco2`` (mol C m-2 yr-1,
    **positive into the ocean** like the Chau et al. product and
    :func:`to_chau_units`; the file is sea-to-air positive, flipped here
    unless ``positive="out_of_ocean"``), ``dpco2`` (sea - air pCO2, µatm),
    ``spco2`` (µatm), ``box_flux`` (Tg C/yr, same sign as ``fgco2``) and the
    box ``area`` (m2, coordinate)."""
    import pandas as pd
    if path is None:
        from .paths import obs_dir
        from .datarepo import repo_path
        path = os.path.join(obs_dir(create=False), repo_path(TAKAHASHI_FILE))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: pp.download_observations() fetches {TAKAHASHI_FILE} from the pypisces "
                                "data repository")
    rows = []
    cols = None
    with open(path, errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0].upper() == "LAT" and len(parts) >= 6:
                cols = [c.upper() for c in parts]
                continue
            if cols is None:
                continue
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            if len(vals) == len(cols):
                rows.append(vals)
    if not rows:
        raise ValueError(f"{path}: no data row after a 'LAT LON ...' header")
    df = pd.DataFrame(rows, columns=cols)
    pick = lambda *names: next((c for c in cols if any(c.startswith(n) for n in names)), None)   # noqa: E731
    c_fm2 = pick("FLUXM2", "FLUX_MOL")
    c_tf = pick("TFLUX", "BOXFLUX")
    c_dp, c_ps, c_ar = pick("DELTA_PCO2"), pick("PCO2_SW"), pick("AREA")
    sign = -1.0 if positive == "into_ocean" else 1.0
    lon_e = df["LON"].to_numpy()
    df["LONW"] = (lon_e + 180.0) % 360.0 - 180.0
    lat_c = np.arange(df["LAT"].min(), df["LAT"].max() + 2.0, 4.0)
    lon_c = np.arange(-177.5, 180.0, 5.0)
    il = np.rint((df["LAT"].to_numpy() - lat_c[0]) / 4.0).astype(int)
    jl = np.rint((df["LONW"].to_numpy() + 177.5) / 5.0).astype(int)

    def grid(col, f=1.0):
        a = np.full((lat_c.size, lon_c.size), np.nan)
        if col is not None:
            a[il, jl] = df[col].to_numpy() * f
        return a

    d2 = ("lat", "lon")
    area_full = (6371e3 ** 2 * np.deg2rad(5.0) * (np.sin(np.deg2rad(lat_c + 2)) - np.sin(np.deg2rad(lat_c - 2))))
    area = grid(c_ar, 1e12)
    area = np.where(np.isfinite(area), area, area_full[:, None] * np.ones(lon_c.size))
    ds = xr.Dataset({
        "fgco2": (d2, grid(c_fm2, sign), {"units": "mol m-2 yr-1", "long_name": "air-sea CO2 flux (annual mean)",
                                          "positive": "into the ocean" if sign < 0 else "out of the ocean"}),
        "dpco2": (d2, grid(c_dp), {"units": "uatm", "long_name": "sea - air pCO2 difference (reference year 2000)"}),
        "spco2": (d2, grid(c_ps), {"units": "uatm", "long_name": "surface ocean pCO2 (reference year 2000)"}),
        "box_flux": (d2, grid(c_tf, sign), {"units": "TgC/yr", "long_name": "air-sea CO2 flux integrated over the box"}),
    }, coords={"lat": lat_c, "lon": lon_c, "area": (d2, area, {"units": "m2"})},
        attrs={"title": "Takahashi et al. (2009) climatological air-sea CO2 flux, reference year 2000",
               "citation": TAKAHASHI_CITATION, "grid": "4° latitude x 5° longitude boxes",
               "gas_transfer": "Sweeney et al. (2007) (SW06 columns)",
               "fgco2_sign": "positive into the ocean" if sign < 0 else "positive out of the ocean",
               "global_flux_PgC_yr": float(np.nansum(grid(c_tf, sign))) * 1e-3 if c_tf else np.nan,
               "source_file": os.path.basename(path)})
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
    u = u.replace(".", "").replace("·", "").replace("{", "").replace("}", "").replace("year", "yr")
    u = u.replace("per", "/").replace("mol(c)", "molc").replace("molco2", "mol").replace("gramsc", "gc")
    u = u.replace("m2", "m-2") if ("/m2" not in u and "m-2" not in u and "m2" in u) else u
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
        "molm-2yr-1": 1.0, "mol/m2/yr": 1.0, "molcm-2yr-1": 1.0, "molc/m2/yr": 1.0, "mol/m2/a": 1.0,
        "molm-2a-1": 1.0, "molcm-2a-1": 1.0,
        "molm-2d-1": 365.25, "mol/m2/d": 365.25, "mmolm-2s-1": SECONDS_PER_YEAR * 1e-3,
        "gcm-2d-1": 365.25 / 12.011, "gc/m2/d": 365.25 / 12.011, "mgcm-2d-1": 365.25e-3 / 12.011,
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
    region, model against the product. Returns ``(fig, axes)``. With no
    month in common, a :class:`~pypisces.periods.NoOverlapWarning` and both
    are still drawn, each over its own period (seasonal cycles over each
    own record)."""
    import matplotlib.pyplot as plt
    if model is not None and obs is not None:
        from .periods import check_overlap
        check_overlap(model, obs, "CO2 flux budget")    # prints the periods; warns if no common month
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
            row[0].plot(x, ts.values, color=col, lw=2.6 if lab == model_label else 1.5, label=lab)
            row[1].plot(range(1, 13), s.groupby("time.month").mean("time").values, color=col, marker="o", ms=5)
        row[0].set_title(f"{r}: {'annual ' if annual else ''}air-sea CO2 flux (positive: sink)", fontsize="medium")
        row[0].set_ylabel("PgC/yr")
        row[1].set_title("mean seasonal cycle", fontsize="medium")
        row[1].set_xticks(range(1, 13))
        row[1].set_xticklabels(list("JFMAMJJASOND"))
        for a in row:
            a.axhline(0, color="0.6", lw=1.0)
            a.grid(alpha=0.3)
    axes[0][0].legend(fontsize="small")
    return fig, axes


# ----------------------------------------------------------- several products
def co2_flux_budget_table(flux, grid, products, regions=None, verbose=True):
    """Mean air-sea CO2 flux (PgC/yr, positive = ocean sink) of the model and
    of observation-based products, per region, over the same coverage.

    ``flux``: model flux (mol C m-2 yr-1, positive into the ocean,
    :func:`to_chau_units`), native ORCA ([time,] y, x). ``products``:
    ``{name: fgco2}`` regular-grid fields with or without a time axis (e.g.
    ``{"Chau et al. (2022)": chau.fgco2, "Takahashi et al. (2009)":
    taka.fgco2}``). For a product with a time axis, both are averaged over
    their common months (all months when there is none, with a message);
    a climatology is compared with the model mean of all its months.
    ``regions``: None (global and latitude bands), or a RECCAP2-like
    :class:`~pypisces.RegionMask` factory ``lambda target: mask`` (e.g.
    ``lambda t: pp.reccap2_masks(target=t)["open_ocean"]``).

    Returns a DataFrame (rows: regions) with, per product, ``<name>``, the
    model on the product grid and coverage ``model on <name> coverage``,
    and ``model (whole ocean)``."""
    import pandas as pd
    from .assessment import on_obs_grid
    from .periods import align_months
    whole = flux.mean("time") if "time" in flux.dims else flux
    cols = {}
    rmask_model = regions(grid) if regions is not None else None
    cols["model (whole ocean)"] = co2_flux_budget(whole, grid, regions=rmask_model).flux.to_pandas()
    for name, fg in products.items():
        m = flux
        if "time" in fg.dims and "time" in flux.dims:
            m_c, o_c = align_months(flux, fg, f"CO2 flux vs {name}", verbose=verbose)
            if m_c is None:
                if verbose:
                    print(f"[{name}] no common month: climatological means of both records")
                m, o = flux.mean("time"), fg.mean("time")
            else:
                m, o = m_c.mean("time"), o_c.mean("time")
        else:
            o = fg.mean("time") if "time" in fg.dims else fg
            m = flux.mean("time") if "time" in flux.dims else flux
            if verbose:
                note = fg.attrs.get("title", "")
                print(f"[{name}] climatology{(' (' + note + ')') if note else ''}: model mean of all its months")
        o = o.compute()
        on = on_obs_grid(m, grid, o).compute()
        rm = regions(o) if regions is not None else None
        cols[name] = co2_flux_budget(o, regions=rm).flux.to_pandas()
        cols[f"model on {name} coverage"] = co2_flux_budget(on.where(o.notnull()), regions=rm).flux.to_pandas()
    df = pd.DataFrame(cols)
    df.index.name = "region"
    return df


def plot_co2_flux_budget_bars(table, ax=None, title="Mean air-sea CO2 flux (positive: ocean sink)",
                              colors=None):
    """Grouped bars of :func:`co2_flux_budget_table` (PgC/yr per region)."""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(table) * max(1, len(table.columns) / 3)), 4.6))
    else:
        fig = ax.figure
    n = len(table.columns)
    x = np.arange(len(table))
    w = 0.8 / n
    pal = list(colors or ("tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:olive"))
    prod = [c for c in table.columns if not c.startswith("model")]
    pcol = {p: pal[i % len(pal)] for i, p in enumerate(prod)}
    for k, c in enumerate(table.columns):
        if c == "model (whole ocean)":
            col, hatch, alpha = "tab:red", None, 0.9
        elif c.startswith("model on "):
            col, hatch, alpha = pcol.get(c[len("model on "):].replace(" coverage", ""), "0.5"), "//", 0.45
        else:
            col, hatch, alpha = pcol[c], None, 0.9
        ax.bar(x - 0.4 + w * (k + 0.5), table[c].values, w, label=c, color=col, edgecolor="k", lw=0.9, hatch=hatch,
               alpha=alpha)
    ax.axhline(0, color="k", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, rotation=15, ha="right")
    ax.set_ylabel("PgC/yr")
    ax.set_title(title)
    ax.legend(fontsize="small", ncol=2)
    ax.grid(alpha=0.3, axis="y")
    return fig, ax
