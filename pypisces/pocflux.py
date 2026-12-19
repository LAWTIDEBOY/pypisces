"""Vertical fluxes of particulate organic carbon (POC): the global POC flux
database of the pypisces data repository, model fluxes (online PISCES
``EXPC``-like 3-D export, or rebuilt offline from the POC and GOC
concentrations and the PISCES sinking speeds) and match-ups in space and
time.

* :func:`open_poc_flux` reads ``Global_POC_Database_2026-08-14.csv``
  (sediment traps, 234Th, ...; POC flux in mg C m-2 d-1).
* :func:`model_poc_flux` gives the model flux in mg C m-2 d-1, online
  (``method="online"``: ``EXPC``, ``expc``...) or offline
  (``method="offline"``: ws_POC * POC + ws_GOC * GOC).
* :func:`poc_flux_matchup` pairs every measurement with the model **at the
  same place and depth, in the same year and month(s)**: a measurement
  with a deployment window (sediment trap) is compared with the model
  averaged over the months of the window, weighted by the days of each
  month in the window.
* :func:`poc_flux_stats`, :func:`martin_b`, :func:`plot_poc_flux_matchup`,
  :func:`plot_poc_flux_map`.
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr

POC_FLUX_FILE = "Global_POC_Database_2026-08-14.csv"
MGC_PER_MOL = 12.011e3                    # mg C per mol C

# column of the database (header without the "[unit]" part) -> standard name
COLUMNS = {"Latitude": "lat", "Longitude": "lon", "Depth": "depth", "Date": "date",
           "Date_deployment": "date_start", "Date_recovery": "date_end", "Duration": "duration",
           "Duration_unit": "duration_unit", "POC_converted": "poc_flux", "General_category": "category",
           "Instrument": "instrument", "POC_method": "method", "Ocean": "ocean", "Land_flag": "land_flag",
           "Reference": "reference", "ID_Publisher": "source", "ID": "id"}

# PISCES / CMIP names of the 3-D sinking flux of POC (online), and of the concentrations
ONLINE_NAMES = ("EXPC", "expc", "EPC", "epc", "POCFLX", "pocflux", "Expc")
EXPORT_100_NAMES = ("EPC100", "epc100")
POC_NAMES = ("POC", "poc")
GOC_NAMES = ("GOC", "goc")

# defaults of namelist_pisces_ref (&nampissink): check your namelist_pisces_cfg
PISCES_SINKING = {"wsbio": 2.0, "wsbio2": 50.0, "wsbio2max": 50.0, "wsbio2scale": 5000.0}

DEPTH_LAYERS = ((0, 200), (200, 1000), (1000, 7000))


# ------------------------------------------------------------------ reading
def _default_path():
    from .datarepo import repo_path
    from .paths import obs_dir
    return os.path.join(obs_dir(), repo_path(POC_FLUX_FILE))


# measurement kinds (column ``kind``), from General_category, then Instrument
KINDS = ("sediment trap", "thorium", "ctd/rosette", "sediment core", "trawl/dredge", "other")
WATER_COLUMN = ("sediment trap", "thorium", "ctd/rosette", "other")      # default selection
TRAP_TYPES = ("moored", "drifting", "unknown")
# names accepted in ``kinds=`` (case and spaces ignored)
KIND_ALIASES = {"trap": "sediment trap", "traps": "sediment trap", "sedimenttrap": "sediment trap",
                "sedimenttraps": "sediment trap", "th234": "thorium", "234th": "thorium", "th": "thorium",
                "ctd": "ctd/rosette", "rosette": "ctd/rosette", "ctdrosette": "ctd/rosette",
                "core": "sediment core", "corer": "sediment core", "cores": "sediment core",
                "trawl": "trawl/dredge", "dredge": "trawl/dredge", "trawlsledgedredge": "trawl/dredge"}


def _kind(category, instrument):
    c, i = str(category).lower(), str(instrument).lower()
    for s in (c, i):
        if "trap" in s or "mooring" in s or "drifter" in s:
            return "sediment trap"
        if "thor" in s or "234" in s:
            return "thorium"
        if "ctd" in s or "rosette" in s:
            return "ctd/rosette"
        if "core" in s or "corer" in s or "grab" in s:
            return "sediment core"
        if "trawl" in s or "dredge" in s or "sledge" in s:
            return "trawl/dredge"
    return "other"


def _trap_type(kind, instrument):
    if kind != "sediment trap":
        return ""
    i = str(instrument).lower()
    if "drift" in i or "floating" in i or "neutrally" in i:
        return "drifting"
    if "moor" in i:
        return "moored"
    return "unknown"


def resolve_kinds(kinds):
    """Kinds selected by ``kinds``: "all", "water column" (default: traps,
    234Th, CTD/rosette and other water-column methods, no sediment cores or
    trawls), a kind or alias ("traps", "thorium", "th234", "ctd", "core",
    "trawl"...), or a list of them."""
    if kinds is None:
        kinds = "water column"
    items = [kinds] if isinstance(kinds, str) else list(kinds)
    out = []
    for k in items:
        key = re.sub(r"[\s_/-]", "", str(k).lower())
        if key == "all":
            out += list(KINDS)
        elif key in ("watercolumn", "water", "default"):
            out += list(WATER_COLUMN)
        else:
            name = KIND_ALIASES.get(key, next((kk for kk in KINDS if re.sub(r"[\s/]", "", kk) == key), None))
            if name is None:
                raise ValueError(f"unknown POC flux kind {k!r}: one of {KINDS}, 'all', 'water column' or "
                                 f"{sorted(KIND_ALIASES)}")
            out.append(name)
    return tuple(dict.fromkeys(out))


def open_poc_flux(path=None, kinds="water column", trap_types=None, depth_min=None, depth_max=None, start=None,
                  end=None, drop_land=True, verbose=True):
    """Read the global POC flux database (CSV) of the pypisces data
    repository as a DataFrame.

    Columns: ``lon`` ([-180, 180)), ``lat``, ``depth`` (m), ``poc_flux``
    (mg C m-2 d-1, the database's ``POC_converted``), ``time`` (middle of the
    deployment when the deployment and recovery dates are given, else
    ``Date``), ``date_start``, ``date_end`` (deployment window, NaT
    otherwise), ``duration_days``, ``kind`` (from ``General_category``, then
    ``Instrument``: "sediment trap", "thorium", "ctd/rosette", "sediment
    core", "trawl/dredge", "other"), ``trap_type`` ("moored": instrument
    "Mooring..."; "drifting": "Drifter..."; "unknown"), ``category``,
    ``instrument``, ``method``, ``ocean``, ``reference``, ``id``.

    Selection:

    * ``kinds``: "water column" (default: every kind except sediment cores
      and trawls/dredges, which sample the sea floor, not sinking particles),
      "all", one kind or alias ("traps", "thorium", "th234", "ctd", "core",
      "trawl"...) or a list, e.g. ``kinds=["traps", "thorium"]``;
    * ``trap_types``: "moored", "drifting", "unknown" or a list (traps only;
      the other kinds are kept);
    * ``depth_min``/``depth_max`` (m), ``start``/``end`` (dates).

    Rows without position, depth, date or flux, with a negative flux, or on
    land (``Land_flag``) are dropped (counted in ``attrs["n_dropped"]``).
    :func:`poc_flux_inventory` lists the kinds, categories and instruments.
    """
    path = _default_path() if path is None else os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: pp.download_observations(**pp.download_settings()) "
                                "(group 'poc' of the data repository)")
    raw = pd.read_csv(path, low_memory=False, on_bad_lines="skip")
    ren = {}
    for c in raw.columns:
        key = re.sub(r"\s*\[.*\]\s*$", "", str(c)).strip()
        if key in COLUMNS:
            ren[c] = COLUMNS[key]
    df = raw.rename(columns=ren)
    missing = [c for c in ("lat", "lon", "depth", "poc_flux", "date") if c not in df]
    if missing:
        raise KeyError(f"{path}: columns {missing} not found; header: {list(raw.columns)}")
    n0 = len(df)
    for c in ("lat", "lon", "depth", "poc_flux", "duration"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("date", "date_start", "date_end"):
        df[c] = pd.to_datetime(df[c], errors="coerce") if c in df else pd.NaT
    win = df["date_start"].notna() & df["date_end"].notna() & (df["date_end"] >= df["date_start"])
    df.loc[~win, ["date_start", "date_end"]] = pd.NaT
    df["time"] = df["date"].where(~win, df["date_start"] + (df["date_end"] - df["date_start"]) / 2)
    dur = (df["date_end"] - df["date_start"]).dt.total_seconds() / 86400
    if "duration" in df:
        unit = df.get("duration_unit", pd.Series("days", index=df.index)).astype(str).str.lower()
        given = df["duration"] / np.where(unit.str.startswith("h"), 24.0, 1.0)
        dur = dur.fillna(given)
    df["duration_days"] = dur
    for c in ("category", "instrument", "ocean", "reference", "method"):
        df[c] = df[c].fillna("").astype(str).str.strip() if c in df else ""
    df["kind"] = [_kind(a, b) for a, b in zip(df["category"], df["instrument"])]
    df["trap_type"] = [_trap_type(a, b) for a, b in zip(df["kind"], df["instrument"])]
    df["lon"] = (df["lon"] + 180) % 360 - 180
    ok = (np.isfinite(df["lat"]) & np.isfinite(df["lon"]) & np.isfinite(df["depth"]) & np.isfinite(df["poc_flux"])
          & df["time"].notna() & (df["lat"].abs() <= 90) & (df["depth"] >= 0) & (df["poc_flux"] >= 0))
    if drop_land and "land_flag" in df:
        ok &= ~df["land_flag"].astype(str).str.strip().str.lower().isin(("true", "1", "yes"))
    df = df[ok]
    n_valid = len(df)
    sel = resolve_kinds(kinds)
    df = df[df["kind"].isin(sel)]
    if trap_types is not None:
        tt = [trap_types] if isinstance(trap_types, str) else list(trap_types)
        df = df[(df["kind"] != "sediment trap") | df["trap_type"].isin(tt)]
    if depth_min is not None:
        df = df[df["depth"] >= depth_min]
    if depth_max is not None:
        df = df[df["depth"] <= depth_max]
    if start is not None:
        df = df[df["time"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["time"] <= pd.Timestamp(end)]
    keep = ["lon", "lat", "depth", "poc_flux", "time", "date_start", "date_end", "duration_days", "kind",
            "trap_type", "category", "instrument", "method", "ocean", "reference"] + [c for c in ("id", "source")
                                                                                  if c in df]
    df = df[keep].reset_index(drop=True)
    df.attrs.update(source=path, units="mg C m-2 d-1", n_read=n0, n_dropped=n0 - n_valid,
                    n_not_selected=n_valid - len(df), kinds=sel)
    if verbose:
        if len(df):
            print(f"POC flux database: {len(df)} measurements selected ({', '.join(sel)}; {n_valid - len(df)} "
                  f"not selected, {n0 - n_valid} invalid), "
                  f"{df.time.min():%Y-%m} – {df.time.max():%Y-%m}, {df.depth.min():.0f}–{df.depth.max():.0f} m; "
                  + ", ".join(f"{k}: {v}" for k, v in df["kind"].value_counts().items()))
        else:
            print("POC flux database: no measurement selected")
    return df


def poc_flux_inventory(obs=None, by=("kind", "trap_type", "category", "instrument")):
    """Number of measurements per kind, trap type, ``General_category`` and
    ``Instrument`` (with depth range and period), to choose ``kinds=``.
    ``obs``: a table from :func:`open_poc_flux` (default: the whole database,
    ``kinds="all"``)."""
    if obs is None:
        obs = open_poc_flux(kinds="all", verbose=False)
    by = [c for c in ([by] if isinstance(by, str) else by) if c in obs]
    g = obs.groupby(by, dropna=False)
    return g.agg(n=("poc_flux", "size"), depth_min=("depth", "min"), depth_max=("depth", "max"),
                 first=("time", "min"), last=("time", "max"), median_flux=("poc_flux", "median")
                 ).sort_values("n", ascending=False)


# ----------------------------------------------------------- model fluxes
_AMOUNT = {"kg": 1e6, "mg": 1.0, "g": 1e3, "nmol": MGC_PER_MOL * 1e-9, "umol": MGC_PER_MOL * 1e-6,
           "µmol": MGC_PER_MOL * 1e-6, "mmol": MGC_PER_MOL * 1e-3, "mol": MGC_PER_MOL}


def to_mgc_m2_d(da, units=None):
    """Convert a carbon flux (mol, mmol, µmol, g, mg, kg [C] per m2 per s,
    h, d or yr) to mg C m-2 d-1, from ``da.attrs["units"]`` or ``units``."""
    u0 = units or da.attrs.get("units", "")
    u = u0.lower().replace(" ", "").replace("**", "").replace("^", "").replace("{", "").replace("}", "")
    u = u.replace("μ", "µ").replace("micro", "µ").replace("milli", "m").replace("(c)", "").replace("carbon", "")
    m = re.match(r"(kg|mg|g|nmol|umol|µmol|mmol|mol)", u)
    if not m or not ("m-2" in u or "/m2" in u or "m2" in u):
        raise ValueError(f"cannot read the flux units {u0!r}: pass units=... (e.g. 'mol/m2/s')")
    rest = u[m.end():]
    if re.search(r"(/s\b|/s/|s-1|/sec|/second)", rest) or rest.endswith("/s"):
        per_day = 86400.0
    elif re.search(r"(/d\b|/d/|d-1|/day|day-1)", rest) or rest.endswith("/d"):
        per_day = 1.0
    elif re.search(r"(/h\b|h-1|/hr|/hour)", rest) or rest.endswith("/h"):
        per_day = 24.0
    elif re.search(r"(/yr|yr-1|/y\b|y-1|/year|year-1|/a\b|a-1)", rest) or rest.endswith("/y"):
        per_day = 1 / 365.25
    else:
        raise ValueError(f"no time unit in the flux units {u0!r}: pass units=...")
    out = da * (_AMOUNT[m.group(1)] * per_day)
    return out.assign_attrs({k: v for k, v in da.attrs.items() if k != "units"}, units="mg C m-2 d-1")


def _find(datasets, names):
    for ds in datasets:
        if isinstance(ds, xr.DataArray):
            if ds.name in names:
                return ds
            continue
        for n in names:
            if n in ds.data_vars:
                return ds[n]
    return None


def pisces_goc_sinking(depth, ws_goc=None, ws_goc_max=None, scale=None, mld=None, heup=None):
    """Sinking speed of the big particles (GOC) in m/d, as PISCES
    ``p4zsink``: ``wsbio2`` down to max(MLD, euphotic depth), then increasing
    linearly with depth, ``wsbio2 + max(0, wsbio2max - wsbio2) * (z - zmax) /
    wsbio2scale``. Defaults: ``PISCES_SINKING`` (namelist_pisces_ref, where
    wsbio2max = wsbio2: constant 50 m/d). ``mld``, ``heup``: DataArrays
    (time, y, x) or numbers; zmax = 0 without them."""
    p = PISCES_SINKING
    w0 = p["wsbio2"] if ws_goc is None else ws_goc
    w1 = p["wsbio2max"] if ws_goc_max is None else ws_goc_max
    sc = p["wsbio2scale"] if scale is None else scale
    zmax = 0.0
    for h in (mld, heup):
        if h is not None:
            zmax = np.maximum(zmax, h)
    return w0 + max(0.0, w1 - w0) * np.maximum(0.0, depth - zmax) / sc


def model_poc_flux(*datasets, method="auto", ws_poc=None, ws_goc=None, ws_goc_max=None, ws_goc_scale=None,
                   mld=None, heup=None, units=None, components=False, namelist=None):
    """Model sinking flux of POC in mg C m-2 d-1 (DataArray with ``depth``).

    ``datasets``: one or several model Datasets (``ptrc_T``, ``diad_T``...,
    from :func:`pypisces.open_nemo`), searched in turn.

    * ``method="online"``: the 3-D flux written by the model (``EXPC`` in
      PISCES ``diad_T``, CMIP ``expc``...; units read from the file, mol m-2
      s-1 in PISCES). With only ``EPC100`` (export at 100 m, 2-D) the field
      has no depth and ``attrs["export_depth"] = 100``.
    * ``method="offline"``: rebuilt from the concentrations of small
      (``POC``, sinking at ``ws_poc``, PISCES ``wsbio`` = 2 m/d) and big
      particles (``GOC``, sinking at :func:`pisces_goc_sinking`, ``wsbio2`` =
      50 m/d, increasing below max(``mld``, ``heup``) when ``ws_goc_max`` >
      ``ws_goc``): F = ws_POC POC + ws_GOC GOC, at the T levels. With
      constant sinking speeds the monthly mean flux is exact (linear in the
      concentrations).
    * ``"auto"``: online if found, otherwise offline.

    ``namelist``: PISCES namelist path(s) or a dict from
    :func:`pypisces.read_namelist`, for the ``namp4zsink`` speeds.
    ``components=True`` (offline) returns a Dataset with ``poc_flux``,
    ``flux_poc`` and ``flux_goc``.
    """
    if namelist is not None:                     # namp4zsink speeds; explicit arguments win
        from .namelist import pisces_settings
        sk = pisces_settings(namelist, verbose=False)["sinking"]
        ws_poc = sk.get("ws_poc") if ws_poc is None else ws_poc
        ws_goc = sk.get("ws_goc") if ws_goc is None else ws_goc
        ws_goc_max = sk.get("ws_goc_max") if ws_goc_max is None else ws_goc_max
        ws_goc_scale = sk.get("ws_goc_scale") if ws_goc_scale is None else ws_goc_scale
    if method not in ("auto", "online", "offline"):
        raise ValueError("method must be 'auto', 'online' or 'offline'")
    if method in ("auto", "online"):
        da = _find(datasets, ONLINE_NAMES)
        if da is not None and "depth" in da.dims:
            out = to_mgc_m2_d(da, units).rename("poc_flux")
            return out.assign_attrs(method=f"online ({da.name})", long_name="POC sinking flux")
        e = _find(datasets, EXPORT_100_NAMES)
        if e is not None and (da is None or "depth" not in da.dims):
            out = to_mgc_m2_d(e, units).rename("poc_flux")
            return out.assign_attrs(method=f"online ({e.name}, 100 m only)", export_depth=100.0,
                                    long_name="POC export at 100 m")
        if method == "online":
            raise KeyError(f"no online POC flux among {ONLINE_NAMES + EXPORT_100_NAMES}: use method='offline'")
    from .obs import convert_units
    poc, goc = _find(datasets, POC_NAMES), _find(datasets, GOC_NAMES)
    if poc is None or goc is None:
        raise KeyError(f"offline POC flux: needs {POC_NAMES} and {GOC_NAMES} (ptrc_T) in the datasets")
    poc_m = convert_units(poc, "mmol/m3")
    goc_m = convert_units(goc, "mmol/m3")
    w_poc = PISCES_SINKING["wsbio"] if ws_poc is None else ws_poc
    w_goc = pisces_goc_sinking(goc_m["depth"], ws_goc, ws_goc_max, ws_goc_scale, mld, heup)
    f_poc = (poc_m * w_poc * MGC_PER_MOL * 1e-3).assign_attrs(units="mg C m-2 d-1")
    f_goc = (goc_m * w_goc * MGC_PER_MOL * 1e-3).assign_attrs(units="mg C m-2 d-1")
    tot = (f_poc + f_goc).rename("poc_flux").assign_attrs(
        units="mg C m-2 d-1", long_name="POC sinking flux",
        method=f"offline (ws_POC {w_poc:g} m/d, ws_GOC {PISCES_SINKING['wsbio2'] if ws_goc is None else ws_goc:g} m/d"
               + ("" if (ws_goc_max or PISCES_SINKING["wsbio2max"]) <= (ws_goc or PISCES_SINKING["wsbio2"])
                  else ", increasing with depth") + ")")
    if components:
        return xr.Dataset({"poc_flux": tot, "flux_poc": f_poc, "flux_goc": f_goc}, attrs=tot.attrs)
    return tot


#: online flux names (3-D, then 100 m) and tracer of each mineral; CaCO3 in mol C, opal in mol Si
MINERALS = {
    "caco3": {"online": ("EXPCAL", "expcal", "expcalc"), "export_100": ("EPCAL100", "epcalc100", "epcal100"),
              "tracer": ("CAL", "cal", "calc"), "label": "CaCO3", "element": "C"},
    "opal": {"online": ("EXPSI", "expsi", "expsil"), "export_100": ("EPSI100", "epsi100"),
             "tracer": ("GSI", "gsi", "bsi"), "label": "opal", "element": "Si"},
}


def model_mineral_flux(*datasets, mineral="caco3", method="auto", ws_goc=None, ws_goc_max=None,
                       ws_goc_scale=None, mld=None, heup=None, units=None, namelist=None):
    """Sinking flux of calcite (``mineral="caco3"``, mmol C m-2 d-1) or
    biogenic silica (``"opal"``, mmol Si m-2 d-1), DataArray with ``depth``.

    * **online**: PISCES ``EXPCAL`` / ``EXPSI`` (3-D, ``diad_T``), or
      ``EPCAL100`` / ``EPSI100`` (100 m only: 2-D, ``attrs["export_depth"]``),
      converted from their ``units`` (mol m-2 s-1 by default);
    * **offline**: the big-particle tracer (``CAL``, ``GSI``, ``ptrc_T``)
      times the GOC sinking speed, as in PISCES ``p4zsink``
      (:func:`pisces_goc_sinking`; ``ws_goc``..., or ``namelist=``).

    ``method="auto"``: online when written, offline otherwise."""
    key = mineral.lower().replace("calcite", "caco3").replace("bsi", "opal").replace("silica", "opal")
    if key not in MINERALS:
        raise ValueError(f"mineral: {list(MINERALS)}")
    spec = MINERALS[key]
    if namelist is not None:
        from .namelist import pisces_settings
        sk = pisces_settings(namelist, verbose=False)["sinking"]
        ws_goc = sk.get("ws_goc") if ws_goc is None else ws_goc
        ws_goc_max = sk.get("ws_goc_max") if ws_goc_max is None else ws_goc_max
        ws_goc_scale = sk.get("ws_goc_scale") if ws_goc_scale is None else ws_goc_scale
    out_units = f"mmol {spec['element']} m-2 d-1"
    name = f"{key}_flux"
    if method in ("auto", "online"):
        for names, depth100 in ((spec["online"], False), (spec["export_100"], True)):
            da = _find(datasets, names)
            if da is not None and (depth100 or "depth" in da.dims):
                f = to_mgc_m2_d(da, units) * 1e3 / MGC_PER_MOL           # mol-based units -> mmol m-2 d-1
                f = f.rename(name).assign_attrs(units=out_units, method=f"online ({da.name}"
                                                + (", 100 m only)" if depth100 else ")"),
                                                long_name=f"{spec['label']} sinking flux")
                if depth100:
                    f.attrs["export_depth"] = 100.0
                return f
        if method == "online":
            raise KeyError(f"no online {spec['label']} flux among {spec['online'] + spec['export_100']}")
    from .obs import convert_units
    tr = _find(datasets, spec["tracer"])
    if tr is None:
        raise KeyError(f"offline {spec['label']} flux: needs {spec['tracer']} (ptrc_T) in the datasets")
    c = convert_units(tr, "mmol/m3")
    w = pisces_goc_sinking(c["depth"], ws_goc, ws_goc_max, ws_goc_scale, mld, heup)
    return (c * w).rename(name).assign_attrs(
        units=out_units, long_name=f"{spec['label']} sinking flux",
        method=f"offline ({tr.name} x GOC sinking speed, {PISCES_SINKING['wsbio2'] if ws_goc is None else ws_goc:g} m/d)")


# ---------------------------------------------------------------- match-ups
def _month_weights(start, end):
    """Months (timestamps on the 15th) of the window [start, end] and the
    number of days of the window in each."""
    edges = pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS")
    if len(edges) == 0:
        edges = pd.DatetimeIndex([start.to_period("M").to_timestamp()])
    out_t, out_w = [], []
    for m0 in edges:
        m1 = m0 + pd.offsets.MonthBegin(1)
        days = (min(m1, end) - max(m0, start)).total_seconds() / 86400
        if days > 0 or len(edges) == 1:
            out_t.append(m0 + pd.Timedelta(days=14))
            out_w.append(max(days, 1e-6))
    return out_t, out_w


def poc_flux_matchup(model, grid=None, obs=None, time="window", kinds=None, trap_types=None, max_window_months=24,
                     depth_tolerance=25.0, label="POC flux", verbose=True, **matchup_kw):
    """Match the POC flux measurements with a model flux (mg C m-2 d-1, e.g.
    :func:`model_poc_flux`), in space (nearest wet model cell, depth
    interpolated between levels) and in time.

    ``time``:

    * ``"window"`` (default): each measurement is paired with the model of
      the **same year and month**; a measurement with a deployment window
      (sediment trap: deployment and recovery dates) with the model averaged
      over every month of the window, weighted by the days of the window in
      each month. All the months must be in the model run, otherwise the
      measurement is rejected (reason "no model time"). Windows longer than
      ``max_window_months`` are rejected.
    * ``"month"``: the model month of the date of the measurement (middle of
      the window) only.
    * ``"climatology"``: the model monthly climatology, same calendar month
      whatever the year (when the run does not cover the observations).

    ``kinds``, ``trap_types``: measurements to use (see
    :func:`open_poc_flux`: "water column", "all", "traps", "thorium"...);
    ``None`` keeps all the rows of ``obs`` (default: the database read with
    ``kinds="water column"``).

    A 2-D field (``attrs["export_depth"]``, e.g. ``EPC100``) is compared with
    the measurements within ``depth_tolerance`` m of that depth.

    Returns the :func:`pypisces.matchup` DataFrame (``obs``, ``model``,
    ``reason``...) with ``kind``, ``category``, ``ocean``, ``reference``,
    ``date_start``, ``date_end`` and ``n_months`` (model months averaged).
    """
    from .diagnostics import climatology
    from .matchup import matchup
    if obs is None:
        obs = open_poc_flux(kinds=kinds or "water column", trap_types=trap_types, verbose=verbose)
    else:
        if kinds is not None:
            obs = obs[obs["kind"].isin(resolve_kinds(kinds))]
        if trap_types is not None and "trap_type" in obs:
            tt = [trap_types] if isinstance(trap_types, str) else list(trap_types)
            obs = obs[(obs["kind"] != "sediment trap") | obs["trap_type"].isin(tt)]
    obs = obs.reset_index(drop=True)
    if time not in ("window", "month", "climatology"):
        raise ValueError("time must be 'window', 'month' or 'climatology'")
    if "export_depth" in model.attrs and "depth" not in model.dims:
        z0 = float(model.attrs["export_depth"])
        obs = obs[(obs["depth"] - z0).abs() <= depth_tolerance].reset_index(drop=True)
        zcol = None
    else:
        zcol = "depth"
    if time == "climatology" and "time" in model.dims:
        model = climatology(model)
    keep = [c for c in ("kind", "trap_type", "category", "instrument", "ocean", "reference") if c in obs]
    # one row per (measurement, model month of its window)
    rows, tt, ww = [], [], []
    too_long = np.zeros(len(obs), bool)
    for n, r in enumerate(obs.itertuples(index=False)):
        if time == "window" and pd.notna(r.date_start) and pd.notna(r.date_end):
            t, w = _month_weights(pd.Timestamp(r.date_start), pd.Timestamp(r.date_end))
            if len(t) > max_window_months:
                too_long[n] = True
                t, w = [pd.Timestamp(r.time)], [1.0]
        else:
            t, w = [pd.Timestamp(r.time)], [1.0]
        rows += [n] * len(t)
        tt += t
        ww += w
    ex = obs.iloc[rows].reset_index(drop=True)
    ex["time_m"] = pd.to_datetime(tt)
    mu = matchup(model, grid, "lon", "lat", zcol, "time_m", obs="poc_flux", data=ex, keep=keep, label=label,
                 verbose=verbose, **matchup_kw)
    mu["row"], mu["w"] = rows, ww
    ok = mu["reason"] == ""
    mu["wv"] = np.where(ok, mu["model"] * mu["w"], 0.0)
    mu["wok"] = np.where(ok, mu["w"], 0.0)
    g = mu.groupby("row")
    agg = g.first()
    nm = g["reason"].apply(lambda s: int((s == "").sum()))
    nall = g.size()
    model_v = g["wv"].sum() / g["wok"].sum().replace(0, np.nan)
    out = agg.drop(columns=["wv", "w", "wok", "time"], errors="ignore")
    out["model"] = np.where(nm == nall, model_v, np.nan)
    bad = g["reason"].apply(lambda s: next((x for x in s if x), ""))
    out["reason"] = np.where(nm == nall, "", np.where(bad == "", "no model time", bad))
    out.loc[too_long[out.index], ["model", "reason"]] = [np.nan, "window too long"]
    out["n_months"] = nall.values
    out = out.reset_index(drop=True)
    out.insert(out.columns.get_loc("obs"), "time", obs["time"].values)
    for c in ("date_start", "date_end", "duration_days"):
        out[c] = obs[c].values
    out.attrs.update(model_name=str(model.name), units="mg C m-2 d-1", n_input=len(obs),
                     n_matched=int((out["reason"] == "").sum()), time_matching=time,
                     method=model.attrs.get("method", ""), kinds=tuple(sorted(obs["kind"].unique())))
    if verbose:
        r = out["reason"].value_counts()
        print(f"[{label}] {out.attrs['n_matched']} of {len(out)} measurements matched (time: {time}; "
              f"{', '.join(out.attrs['kinds'])})"
              + ("" if r.drop("", errors="ignore").empty else "; rejected: "
                 + ", ".join(f"{k} {v}" for k, v in r.drop("", errors="ignore").items())))
        if out.attrs["n_matched"] == 0 and time != "climatology":
            from .periods import NoOverlapWarning
            warnings.warn(f"{label}: no measurement in the model period; time='climatology' compares the "
                          "same calendar months whatever the year", NoOverlapWarning, stacklevel=2)
    return out


def martin_b(depth, flux, zref=100.0, zmin=None):
    """Martin et al. (1987) attenuation exponent: least-squares fit of
    log10 F = log10 F_ref − b log10(z / zref) over the depths ≥ ``zmin``
    (default ``zref``). Returns a dict ``b``, ``f_ref`` (flux at ``zref``)
    and ``n``."""
    z, f = np.asarray(depth, float), np.asarray(flux, float)
    m = np.isfinite(z) & np.isfinite(f) & (f > 0) & (z >= (zref if zmin is None else zmin)) & (z > 0)
    if m.sum() < 3 or np.ptp(np.log10(z[m])) == 0:
        return {"b": np.nan, "f_ref": np.nan, "n": int(m.sum())}
    slope, icpt = np.polyfit(np.log10(z[m] / zref), np.log10(f[m]), 1)
    return {"b": -slope, "f_ref": 10 ** icpt, "n": int(m.sum())}


def poc_flux_stats(mu, by="kind", layers=DEPTH_LAYERS):
    """Statistics of the matched pairs (log10 values: fluxes span orders of
    magnitude), all together, per ``by`` column (e.g. "kind", "ocean") and
    per depth layer (``by`` may be a list, e.g. ``("kind", "trap_type")``). Returns a DataFrame (one row per group): n, r and
    Spearman rho of log10 values, mean log10 ratio, geometric-mean ratio
    model/obs, fraction within a factor 2, median fluxes, Martin b of the
    observations and of the model."""
    from .matchup import matchup_stats
    ok = mu[(mu["reason"] == "") & (mu["obs"] > 0) & (mu["model"] > 0)]
    groups = [("all", ok)]
    for b in ([by] if isinstance(by, str) else list(by or ())):
        if b in ok:
            groups += [(f"{b}: {k}", d) for k, d in ok.groupby(b) if str(k) != ""]
    if layers and "depth" in ok:
        groups += [(f"{a:g}–{b:g} m", ok[(ok.depth >= a) & (ok.depth < b)]) for a, b in layers]
    rows = []
    for name, d in groups:
        if len(d) < 3:
            rows.append({"group": name, "n": len(d)})
            continue
        s = matchup_stats(d["model"].values, d["obs"].values, log=True)
        r = {"group": name, "n": s["n"], "r_log": s["pearson_r"], "rho": s["spearman_rho"],
             "bias_log10": s["bias"], "ratio_geomean": s.get("ratio_geomean", 10 ** s["bias"]),
             "within_factor_2": s.get("within_factor_2"), "median_obs": d["obs"].median(),
             "median_model": d["model"].median()}
        if "depth" in d:
            r["martin_b_obs"] = martin_b(d.depth, d.obs)["b"]
            r["martin_b_model"] = martin_b(d.depth, d.model)["b"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("group")


def plot_poc_flux_matchup(mu, title=None, axes=None, fig=None, zref=100.0):
    """Three panels: model vs observed flux (log-log, coloured by depth,
    statistics), fluxes against depth (points and median profiles of both,
    Martin curves fitted below ``zref``) and the model/obs ratio by depth bin
    and kind. Returns ``(fig, axes, stats)``."""
    import matplotlib.pyplot as plt
    from .matchup import plot_matchup
    ok = mu[(mu["reason"] == "") & (mu["obs"] > 0) & (mu["model"] > 0)]
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    fig = fig or axes[0].figure
    stats = poc_flux_stats(mu)
    if len(ok) == 0:
        for ax in axes:
            ax.text(0.5, 0.5, "no match-up", ha="center", va="center", transform=ax.transAxes)
        return fig, axes, stats
    plot_matchup(ok, log=True, color_by="depth", ax=axes[0], units="mg C m⁻² d⁻¹",
                 title=title or f"POC flux: model ({mu.attrs.get('method', '')}) vs observations")
    ax = axes[1]
    ax.scatter(ok.obs, ok.depth, s=6, c="0.6", alpha=0.5, label="observations")
    ax.scatter(ok.model, ok.depth, s=6, c="tab:red", alpha=0.4, label="model (same place and time)")
    bins = np.array([0, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000])
    zb = pd.cut(ok.depth, bins)
    med = ok.groupby(zb, observed=True)[["obs", "model", "depth"]].median()
    ax.plot(med.obs, med.depth, "k-o", lw=2.6, ms=6, label="median obs")
    ax.plot(med.model, med.depth, "-o", c="darkred", lw=2.6, ms=6, label="median model")
    zz = np.geomspace(zref, max(ok.depth.max(), zref * 1.1), 50)
    for col, c in (("obs", "k"), ("model", "darkred")):
        mb = martin_b(ok.depth, ok[col], zref)
        if np.isfinite(mb["b"]):
            ax.plot(mb["f_ref"] * (zz / zref) ** -mb["b"], zz, "--", c=c, lw=1.5, label=f"Martin fit {col}: b = {mb['b']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("POC flux [mg C m⁻² d⁻¹]")
    ax.set_ylabel("Depth [m]")
    ax.set_title("Flux profiles at the matched points")
    ax.legend(fontsize="small", loc="lower right", markerscale=3)
    ax = axes[2]
    lr = np.log10(ok.model / ok.obs)
    lbins = [0, 150, 500, 1500, 7000]
    cats = pd.cut(ok.depth, lbins, right=False).astype(str)
    kinds = sorted(ok["kind"].unique()) if "kind" in ok else ["all"]
    labels = [f"{a}–{b} m" for a, b in zip(lbins[:-1], lbins[1:])]
    width = 0.8 / max(len(kinds), 1)
    colors = plt.get_cmap("tab10").colors
    for i, k in enumerate(kinds):
        sel = (ok["kind"] == k) if "kind" in ok else np.ones(len(ok), bool)
        data = [lr[sel & (cats == str(pd.Interval(a, b, closed="left")))].values for a, b in zip(lbins[:-1], lbins[1:])]
        pos = np.arange(len(labels)) + (i - (len(kinds) - 1) / 2) * width
        keep = [j for j, d in enumerate(data) if len(d)]
        if keep:
            bp = ax.boxplot([data[j] for j in keep], positions=pos[keep], widths=width * 0.9, patch_artist=True,
                            showfliers=False, medianprops={"color": "k"})
            for b in bp["boxes"]:
                b.set_facecolor(colors[i % 10])
                b.set_alpha(0.6)
            ax.plot([], [], "s", c=colors[i % 10], label=f"{k} (n = {int(sel.sum())})")
    ax.axhline(0, c="k", lw=1.2)
    for y in (np.log10(2), -np.log10(2)):
        ax.axhline(y, c="k", lw=1.0, ls=":")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("log10(model / obs)")
    ax.set_title("Model/obs ratio by depth (dotted: factor 2)")
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig, axes, stats


def plot_poc_flux_map(mu, ax=None, fig=None, title=None, vmax=1.0, s=14):
    """Global map of the measurements: matched points coloured by
    log10(model/obs) (mean per position), rejected ones as grey crosses.
    Land from Natural Earth on disk (nothing is downloaded)."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from .plotting import add_land_and_coastlines, get_fig_ax
    fig, ax = get_fig_ax(ax, fig, (10, 5.5), projection=ccrs.Robinson())
    ax.set_global()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        add_land_and_coastlines(ax, below_surface=True)
    ok = mu[(mu["reason"] == "") & (mu["obs"] > 0) & (mu["model"] > 0)].copy()
    rej = mu[mu["reason"] != ""]
    if len(rej):
        ax.scatter(rej.lon, rej.lat, marker="x", s=8, c="0.6", lw=1.0, transform=ccrs.PlateCarree(),
                   label=f"not matched ({len(rej)})")
    sc = None
    if len(ok):
        ok["lr"] = np.log10(ok.model / ok.obs)
        p = ok.groupby([ok.lon.round(1), ok.lat.round(1)])["lr"].mean().reset_index()
        sc = ax.scatter(p.lon, p.lat, c=p.lr, s=s, cmap="RdBu_r", vmin=-vmax, vmax=vmax, edgecolors="k",
                        linewidths=0.3, transform=ccrs.PlateCarree(), label=f"matched ({len(ok)})", zorder=3)
        plt.colorbar(sc, ax=ax, shrink=0.7, label="log10(model / obs), mean per position")
    ax.legend(loc="lower left", fontsize="small", markerscale=1.5)
    ax.set_title(title or "POC flux measurements and model/obs ratio")
    return fig, ax
