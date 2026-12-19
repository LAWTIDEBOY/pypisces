"""Integrated budgets and depth diagnostics: carbon export, transfer
efficiency, oxygen minimum zones, nutricline.

* **Export** (:func:`flux_at_depth`, :func:`export_budget`): sinking POC flux
  at 100 m, at the base of the mixed layer (annual maximum by default) and at
  1000 m; export ratio (e-ratio, export / NPP) and transfer efficiency
  (F(1000 m) / F(100 m)); area integrals in Pg C yr-1, global and per region.
  Published global export estimates range from about 5 to 12 Pg C yr-1
  (:data:`EXPORT_LITERATURE`).
* **Oxygen minimum zones** (:func:`omz_comparison`): volume and thickness of
  the waters below O2 thresholds (20 and 60 µmol/kg by default), model and
  observations on the same points, and the O2 inventory.
* **Nutricline** (:func:`nutricline_depth`): first depth where NO3 reaches a
  threshold (1 mmol m-3 by default), or depth of the strongest vertical
  gradient.

Fields on the native ORCA grid use the model cell areas and volumes
(``grid``); regular lon/lat fields use spherical cell areas and level
thicknesses from the depth axis (:func:`regular_volume`).
"""
import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["EXPORT_LITERATURE", "LITERATURE", "literature_table", "flux_at_depth", "transfer_efficiency", "export_ratio", "area_integral",
           "export_budget", "plot_export_budget", "regular_volume", "depth_of_threshold", "thickness_below",
           "volume_below", "omz_comparison", "nutricline_depth"]

#: published range of the global POC export (Pg C yr-1), drawn on the budget plot
EXPORT_LITERATURE = {"range": (5.0, 12.0),
                     "references": "Boyd and Trull (2007), Henson et al. (2011), Siegel et al. (2014, ~6), "
                                   "DeVries and Weber (2017); range as summarised by Henson et al. (2024)"}

#: published global estimates (value, range for the plots, unit, references); see :func:`literature_table`
LITERATURE = {
    "NPP": ("48.5 (VGPM-based, incl. 1 from macroalgae); ~52 (CbPM); ~50–60", (48.5, 60.0), "Pg C yr-1",
            "Field et al. (1998, Science); Westberry et al. (2008, Global Biogeochem. Cycles); Henson et al. (2024, "
            "Environ. Res. Lett.)"),
    "POC export (base of the euphotic zone / 100 m)": (
        "~5–12; ~6 (Siegel et al. 2014)", (5.0, 12.0), "Pg C yr-1",
        "Boyd and Trull (2007); Henson et al. (2011); Siegel et al. (2014); DeVries and Weber (2017)"),
    "POC sequestration flux": ("0.33 at 2000 m; 0.72 at the top of the permanent pycnocline", None, "Pg C yr-1",
                               "Guidi et al. (2015, Global Biogeochem. Cycles)"),
    "transfer efficiency to 1000 m": ("~0.25 at high latitudes, ~0.05 in the subtropical gyres; ~0.1 for the Martin "
                                      "curve (b = 0.86)", None, "1",
                                      "Weber et al. (2016, PNAS); Martin et al. (1987)"),
    "CaCO3 export": ("0.90 (0.72–1.05); published estimates 0.4–1.8; 0.6 at 100 m (Buitenhuis et al. 2019)",
                     (0.4, 1.8), "Pg C yr-1",
                     "Battaglia et al. (2016, Biogeosciences); Berelson et al. (2007); Buitenhuis et al. (2019)"),
    "CaCO3 : POC export (rain ratio, 100 m)": ("0.06 ± 0.03 (molar)", (0.03, 0.09), "1",
                                               "Sarmiento et al. (2002, Global Biogeochem. Cycles)"),
    "biogenic silica production": ("240 ± 40; 255 (update)", None, "Tmol Si yr-1",
                                   "Nelson et al. (1995) in Tréguer and De La Rocha (2013); Tréguer et al. (2021)"),
}


def literature_table():
    """Published global estimates (:data:`LITERATURE`) as a DataFrame, to
    show next to a model budget."""
    return pd.DataFrame([(k, v[0], v[2], v[3]) for k, v in LITERATURE.items()],
                        columns=["quantity", "estimate", "units", "references"]).set_index("quantity")

_MGC_DAY_TO_PGC_YR = 365.25 * 1e-18          # mg C d-1 -> Pg C yr-1


# ---------------------------------------------------------------------- helpers
def _hdims(da):
    return [d for d in da.dims if d in ("y", "x", "lat", "lon")]


def _area(da, grid=None):
    if "y" in da.dims and grid is not None:
        return grid.area
    from .diagnostics import regular_area
    return regular_area(da)


def regular_volume(da):
    """Cell volumes (m3) of a regular (depth, lat, lon) field: spherical cell
    areas × level thicknesses (half-way between levels; the first level from
    the surface, the last one as thick as the one above)."""
    from .diagnostics import regular_area
    z = np.asarray(da["depth"].values, float)
    edges = np.r_[0.0, 0.5 * (z[1:] + z[:-1]), z[-1] + 0.5 * (z[-1] - z[-2]) if z.size > 1 else 2 * z[-1]]
    dz = xr.DataArray(np.diff(edges), dims="depth", coords={"depth": da["depth"]})
    return regular_area(da) * dz


def _volume(da, grid=None):
    if "y" in da.dims and grid is not None:
        v = grid.volume
        if "depth" in v.dims and v.sizes["depth"] != da.sizes.get("depth", v.sizes["depth"]):
            v = v.isel(depth=slice(0, da.sizes["depth"]))
        return v.assign_coords(depth=da["depth"]) if "depth" in v.dims else v
    return regular_volume(da)


def _thickness(da, grid=None):
    if "y" in da.dims and grid is not None:
        e3 = grid.e3t
        if "depth" in e3.dims and e3.sizes["depth"] != da.sizes["depth"]:
            e3 = e3.isel(depth=slice(0, da.sizes["depth"]))
        return e3.assign_coords(depth=da["depth"])
    z = np.asarray(da["depth"].values, float)
    edges = np.r_[0.0, 0.5 * (z[1:] + z[:-1]), z[-1] + 0.5 * (z[-1] - z[-2]) if z.size > 1 else 2 * z[-1]]
    return xr.DataArray(np.diff(edges), dims="depth", coords={"depth": da["depth"]})


# ---------------------------------------------------------------------- export
def flux_at_depth(flux, depth=100.0):
    """A field (e.g. the sinking POC flux, dims with ``depth``) interpolated
    linearly at ``depth`` (m): a number, or a field without ``depth`` (e.g.
    the mixed-layer depth, per column and month). NaN below the deepest
    valid level or where the depth is missing."""
    z = np.asarray(flux["depth"].values, float)
    if np.ndim(depth) == 0 and not isinstance(depth, xr.DataArray):
        return flux.interp(depth=float(depth)).drop_vars("depth", errors="ignore")
    d = depth.clip(min=z[0], max=z[-1])
    k1 = xr.apply_ufunc(lambda a: np.clip(np.searchsorted(z, np.nan_to_num(a, nan=z[0]), side="right"), 1, z.size - 1),
                        d, dask="parallelized", output_dtypes=[int])
    z0 = xr.DataArray(z, dims="k").isel(k=k1 - 1)
    zz1 = xr.DataArray(z, dims="k").isel(k=k1)
    w = ((d - z0) / (zz1 - z0)).clip(0, 1)
    f0 = flux.isel(depth=(k1 - 1).compute() if hasattr(k1, "compute") else k1 - 1)
    f1 = flux.isel(depth=k1.compute() if hasattr(k1, "compute") else k1)
    out = (f0 * (1 - w) + f1 * w).where(depth.notnull())
    return out.drop_vars([c for c in ("depth", "k") if c in out.coords])


def transfer_efficiency(flux, z1=100.0, z2=1000.0):
    """Transfer efficiency F(z2) / F(z1) of a sinking flux (default 1000 m /
    100 m); NaN where F(z1) ≤ 0 or the sea floor is above z2."""
    f1, f2 = flux_at_depth(flux, z1), flux_at_depth(flux, z2)
    return (f2 / f1.where(f1 > 0)).rename("transfer_efficiency").assign_attrs(
        units="1", long_name=f"transfer efficiency F({z2:g} m) / F({z1:g} m)")


def export_ratio(export, npp):
    """Export ratio (e-ratio): export / NPP (same units)."""
    return (export / npp.where(npp > 0)).rename("e_ratio").assign_attrs(units="1", long_name="export / NPP")


def area_integral(da, grid=None, region=None):
    """Area integral of a flux in mg C m-2 d-1, in Pg C yr-1 (NaN = 0).
    ``region``: boolean mask on the same grid."""
    a = _area(da, grid)
    if region is not None:
        a = a.where(region, 0.0)
    return (da.fillna(0) * a).sum(_hdims(da)) * _MGC_DAY_TO_PGC_YR


def export_budget(flux, grid=None, npp=None, mld=None, z_export=100.0, z_deep=1000.0, regions=None, caco3=None,
                  opal=None):
    """Global and regional carbon export budget (Pg C yr-1).

    ``flux``: time-mean sinking POC flux (depth, y, x) in mg C m-2 d-1
    (:func:`pypisces.model_poc_flux`, then ``.mean("time")``); ``npp``: NPP
    (mg C m-2 d-1, time mean); ``mld``: mixed-layer depth (m), a map (e.g. the
    annual maximum of the monthly climatology) for the export below the
    mixed layer; ``regions``: a :class:`pypisces.RegionMask` (e.g. the
    RECCAP2 ``open_ocean`` basins) or a dict of boolean masks.

    ``caco3``, ``opal``: sinking fluxes of calcite (mmol C m-2 d-1) and
    biogenic silica (mmol Si m-2 d-1), with ``depth``
    (:func:`pypisces.model_mineral_flux`, time mean).

    Returns a DataFrame, one row per region (``global`` first): NPP, export
    at ``z_export``, export at the MLD, flux at ``z_deep`` (Pg C yr-1),
    e-ratio (export / NPP) and transfer efficiency (flux at ``z_deep`` /
    export), both ratios of the integrals; with the minerals, CaCO3 at
    ``z_export`` and ``z_deep`` (Pg C yr-1), opal (Tmol Si yr-1), and the
    molar CaCO3 : POC and Si : C ratios of the export."""
    fields = {f"export {z_export:g} m": flux_at_depth(flux, z_export)}
    if mld is not None:
        fields["export at MLD"] = flux_at_depth(flux, mld)
    fields[f"flux {z_deep:g} m"] = flux_at_depth(flux, z_deep)
    if npp is not None:
        fields = {"NPP": npp, **fields}
    masks = {"global": None}
    if regions is not None:
        if hasattr(regions, "regions") and hasattr(regions, "mask"):
            masks.update({r: regions.mask(r) for r in regions.regions})
        else:
            masks.update(dict(regions))
    rows = {}
    for name, m in masks.items():
        row = {k: float(area_integral(v, grid, m)) for k, v in fields.items()}
        ex, deep = row[f"export {z_export:g} m"], row[f"flux {z_deep:g} m"]
        if npp is not None:
            row["e-ratio"] = ex / row["NPP"] if row["NPP"] else np.nan
        row["transfer efficiency"] = deep / ex if ex else np.nan
        if caco3 is not None:
            for z in (z_export, z_deep):
                row[f"CaCO3 {z:g} m"] = float(area_integral(flux_at_depth(caco3, z) * 12.011, grid, m))
            row["CaCO3:POC"] = row[f"CaCO3 {z_export:g} m"] / ex if ex else np.nan
        if opal is not None:
            for z in (z_export, z_deep):
                a = _area(opal, grid) if m is None else _area(opal, grid).where(m, 0.0)
                f = flux_at_depth(opal, z)
                row[f"opal {z:g} m (Tmol Si)"] = float((f.fillna(0) * a).sum(_hdims(f))) * 365.25e-15
            ex_tmol = ex * 1e15 / 12.011 / 1e12                   # Pg C -> Tmol C
            row["Si:C"] = row[f"opal {z_export:g} m (Tmol Si)"] / ex_tmol if ex else np.nan
        rows[name] = row
    tab = pd.DataFrame(rows).T
    tab.index.name = "region"
    tab.attrs.update(units="Pg C yr-1; opal Tmol Si yr-1; ratios molar")
    return tab


def plot_export_budget(tables, literature=True, ax=None, title=None):
    """Bar chart of the global export terms (Pg C yr-1) of one or several
    budgets (``tables``: a DataFrame from :func:`export_budget` or a dict
    ``{label: DataFrame}``), with the published range of the global export
    (:data:`EXPORT_LITERATURE`) shaded. Returns ``(fig, ax)``."""
    import matplotlib.pyplot as plt
    from .plotting import get_fig_ax
    if isinstance(tables, pd.DataFrame):
        tables = {"model": tables}
    fig, ax = get_fig_ax(ax, None, (8, 4.5))
    terms = [c for c in next(iter(tables.values())).columns
             if c not in ("NPP", "e-ratio", "transfer efficiency", "CaCO3:POC", "Si:C") and "Tmol" not in c]
    n = len(tables)
    w = 0.8 / n
    for i, (lab, t) in enumerate(tables.items()):
        vals = [t.loc["global", c] for c in terms]
        bars = ax.bar(np.arange(len(terms)) + (i - (n - 1) / 2) * w, vals, w, label=lab)
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize="small")
    if literature:
        lo, hi = EXPORT_LITERATURE["range"]
        k = [j for j, c in enumerate(terms) if c.startswith("export")]
        for j in k:
            ax.fill_between([j - 0.45, j + 0.45], lo, hi, color="0.85", zorder=0,
                            label="published global export" if j == k[0] else None)
        lo, hi = LITERATURE["CaCO3 export"][1]
        kc = [j for j, c in enumerate(terms) if c.startswith("CaCO3") and c.endswith(" 100 m")]
        for j in kc:
            ax.fill_between([j - 0.45, j + 0.45], lo, hi, color="#f3e1c7", zorder=0,
                            label="published CaCO3 export" if j == kc[0] else None)
    ax.set_xticks(range(len(terms)))
    ax.set_xticklabels(terms)
    ax.set_ylabel("Pg C yr$^{-1}$")
    ax.legend(fontsize="small")
    ax.set_title(title or "Global carbon export")
    return fig, ax


# ---------------------------------------------------------------------- depth diagnostics
def depth_of_threshold(da, threshold, direction="above", zmax=None):
    """First depth from the surface where ``da`` crosses ``threshold``:
    ``direction="above"`` (rises to it, e.g. the nitracline) or ``"below"``
    (falls to it, e.g. the top of an oxygen minimum zone), interpolated
    linearly between levels. 0 when the surface is already past the
    threshold, NaN when it is never reached (above ``zmax``)."""
    z = da["depth"]
    if zmax is not None:
        da = da.sel(depth=slice(None, zmax))
        z = da["depth"]
    past = (da >= threshold) if direction == "above" else (da <= threshold)
    past = past & da.notnull()
    anyp = past.any("depth")
    k = past.argmax("depth")                                       # first level past the threshold
    kprev = (k - 1).clip(min=0)
    v1, v0 = da.isel(depth=k), da.isel(depth=kprev)
    z1, z0 = z.isel(depth=k), z.isel(depth=kprev)
    w = ((threshold - v0) / (v1 - v0)).where(k > 0, 1.0).clip(0, 1)
    out = (z0 + w * (z1 - z0)).where(k > 0, 0.0).where(anyp)
    return out.drop_vars("depth", errors="ignore").assign_attrs(units="m")


def thickness_below(da, threshold, grid=None):
    """Thickness (m) of the water column with ``da`` < ``threshold``
    (e.g. the oxygen minimum zone), per column."""
    e3 = _thickness(da, grid)
    return (e3 * (da < threshold)).where(da.notnull()).sum("depth", min_count=1).assign_attrs(units="m")


def volume_below(da, threshold, grid=None, region=None):
    """Volume (m3) of the waters with ``da`` < ``threshold`` (NaN left out)."""
    v = _volume(da, grid)
    sel = (da < threshold) & da.notnull()
    if region is not None:
        sel = sel & region
    return (v * sel).sum([d for d in da.dims if d in ("depth", "y", "x", "lat", "lon")])


def omz_comparison(model, obs, grid=None, thresholds=(20.0, 60.0), units="µmol/kg"):
    """Oxygen minimum zones of the model against observations.

    ``model``: time-mean O2 on the native grid (depth, y, x); ``obs``: O2 on a
    regular grid (depth, lat, lon), in the same units as ``thresholds``
    (µmol/kg for WOA: convert the model with :func:`pypisces.to_obs_units`).
    The model is put on the observation grid and both are compared on their
    common points. Returns a dict: ``table`` (volume below each threshold in
    10^6 km3, model, obs and model / obs; last row: volume-weighted mean O2
    of the common volume), ``model_thickness``
    and ``obs_thickness`` (dicts of maps per threshold, m), ``model_volume``
    (native grid, whole ocean, 10^6 km3 per threshold) and ``model_on_obs``."""
    from .assessment import on_obs_grid
    on = on_obs_grid(model, grid, obs)
    common = on.notnull() & obs.notnull()
    on, ob = on.where(common), obs.where(common)
    vol = regular_volume(ob)
    rows, mth, oth, native = {}, {}, {}, {}
    for t in thresholds:
        vm = float(volume_below(on, t)) * 1e-15                      # m3 -> 10^6 km3
        vo = float(volume_below(ob, t)) * 1e-15
        rows[f"< {t:g} {units}"] = {"model (10^6 km3)": vm, "obs (10^6 km3)": vo,
                                    "model / obs": vm / vo if vo else np.nan}
        mth[t] = thickness_below(on, t).where(common.any("depth"))
        oth[t] = thickness_below(ob, t).where(common.any("depth"))
        native[t] = float(volume_below(model, t, grid)) * 1e-15
    vv = vol.where(common)
    inv_m = float((on * vv).sum() / vv.sum())
    inv_o = float((ob * vv).sum() / vv.sum())
    tab = pd.DataFrame(rows).T
    tab.loc[f"mean O2, common volume ({units})"] = [inv_m, inv_o, inv_m / inv_o if inv_o else np.nan]
    return {"table": tab, "model_thickness": mth, "obs_thickness": oth, "model_volume": native,
            "model_on_obs": on}


def nutricline_depth(no3, threshold=1.0, method="threshold", zmax=500.0):
    """Nutricline depth (m): first depth where NO3 reaches ``threshold``
    (``method="threshold"``, 1 mmol m-3 by default; give the threshold in
    the units of ``no3``), or depth of the strongest increase of NO3 with
    depth above ``zmax`` (``method="gradient"``). Works on native and
    regular grids, with or without a time axis."""
    if method == "threshold":
        out = depth_of_threshold(no3, threshold, "above", zmax=None)
        return out.rename("nutricline_depth").assign_attrs(
            units="m", long_name=f"nutricline depth (NO3 = {threshold:g})")
    if method != "gradient":
        raise ValueError("method: 'threshold' or 'gradient'")
    sub = no3.sel(depth=slice(None, zmax))
    z = sub["depth"]
    grad = sub.diff("depth") / z.diff("depth")
    zm = 0.5 * (z.values[1:] + z.values[:-1])
    grad = grad.assign_coords(depth=zm)
    valid = grad.notnull().any("depth")
    out = grad.fillna(-np.inf).idxmax("depth").where(valid)
    return out.rename("nutricline_depth").assign_attrs(units="m", long_name="depth of the strongest NO3 gradient")
