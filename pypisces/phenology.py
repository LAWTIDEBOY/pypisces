"""Seasonality (phenology) of chlorophyll and primary production.

From a monthly climatology (``month`` = 1–12), at each point:

* **peak**: month of the maximum, refined by a parabola through the three
  months around it (fractional month: 1.0 = mid-January, 12.5 = end of
  December);
* **start** / **end** of the bloom: threshold method of Siegel et al. (2002),
  the first / last crossing of ``median × (1 + threshold)`` (5 % above the
  median by default) around the peak, interpolated linearly between months;
* **duration**: months above the threshold around the peak (12 when the
  whole year is above it: then no start or end);
* **amplitude**: (max − min) / annual mean; ``max``, ``mean``.

Months are cyclic: differences are taken on the circle (−6 to +6 months,
:func:`circular_diff`), so a bloom in December and one in January are one
month apart. Months without data (polar night, sea ice, clouds) count as no
bloom (filled with 0) when at least ``min_valid`` months have data.

The model is split into its phytoplankton groups (PFTs): surface chlorophyll
``NCHL``, ``DCHL``, ``PCHL`` (:func:`pft_surface_chl`) and integrated
production ``INTPPPHYN`` / ``PPPHYN``... (:func:`pft_npp`), next to the total.
"""
import numpy as np
import pandas as pd
import xarray as xr

__all__ = ["PFT_LABELS", "PFT_COLORS", "LAT_BANDS", "pft_surface_chl", "pft_npp", "phenology", "circular_diff",
           "phenology_comparison", "plot_phenology", "plot_phenology_comparison", "seasonal_cycles",
           "plot_seasonal_cycles"]

PFT_LABELS = {"total": "total", "nano": "nanophytoplankton", "diatoms": "diatoms", "pico": "picophytoplankton"}
PFT_COLORS = {"total": "k", "nano": "#2a9d8f", "diatoms": "#e76f51", "pico": "#8e5fb5"}

#: default latitude bands of the seasonal cycles
LAT_BANDS = {"60–90°N": (60, 90), "40–60°N": (40, 60), "15–40°N": (15, 40), "15°S–15°N": (-15, 15),
             "15–40°S": (-40, -15), "40–60°S": (-60, -40), "60–90°S": (-90, -60)}

_CHL = {"total": ("CHL", "chl", "TCHL"), "nano": ("NCHL",), "diatoms": ("DCHL",), "pico": ("PCHL",)}
_NPP2D = {"total": ("INTPP",), "nano": ("INTPPPHYN", "INTPPPHY"), "diatoms": ("INTPPPHYD", "INTPPPHY2"),
          "pico": ("INTPPPHYP",)}
_NPP3D = {"total": ("TPP",), "nano": ("PPPHYN", "PPPHY"), "diatoms": ("PPPHYD", "PPPHY2"), "pico": ("PPPHYP",)}
_MONTHS = "JFMAMJJASOND"


def _first(datasets, names):
    for ds in datasets:
        if ds is None:
            continue
        for n in names:
            if n in ds:
                return ds, n
    return None, None


def pft_surface_chl(*datasets):
    """Surface chlorophyll (mg m-3) of the model, total and per group:
    Dataset with ``total`` and ``nano`` (``NCHL``), ``diatoms`` (``DCHL``),
    ``pico`` (``PCHL``) when written. ``total`` is the sum of the groups when
    they are there (``CHL`` otherwise). ``datasets``: ``ptrc_T`` and any
    other output, searched in turn."""
    from .satellite import model_surface_chl
    out = {}
    for g in ("nano", "diatoms", "pico"):
        ds, n = _first(datasets, _CHL[g])
        if n is not None:
            out[g] = model_surface_chl(xr.Dataset({"NCHL": ds[n]})).rename(g)
    if out:
        out = {"total": sum(out.values()).rename("total"), **out}
    else:
        ds, n = _first(datasets, _CHL["total"])
        if n is None:
            raise KeyError("no chlorophyll (CHL, or NCHL / DCHL / PCHL) in the datasets")
        out["total"] = model_surface_chl(xr.Dataset({"CHL": ds[n]})).rename("total")
    res = xr.Dataset(out)
    for v in res.data_vars:
        res[v].attrs.update(units="mg m-3", long_name=f"surface chlorophyll, {PFT_LABELS[v]}")
    res.attrs.update(variable="Surface chlorophyll", units="mg m-3")
    return res


def pft_npp(*datasets, grid=None, max_depth=None):
    """Vertically integrated net primary production (mg C m-2 d-1), total and
    per group: Dataset with ``total`` and ``nano``, ``diatoms``, ``pico``.
    Integrated fields (``INTPPPHYN``, ``INTPPPHYD``, ``INTPPPHYP``; NEMO 3.6
    ``INTPPPHY``, ``INTPPPHY2``) are used when written, otherwise the 3-D
    ``PPPHYN``... integrated over depth (``grid`` needed). ``total`` is
    ``INTPP`` (or ``TPP`` integrated), or the sum of the groups."""
    from .satellite import model_npp
    out = {}
    for g in ("nano", "diatoms", "pico"):
        ds, n = _first(datasets, _NPP2D[g])
        if n is None:
            ds, n = _first(datasets, _NPP3D[g])
        if n is not None:
            out[g] = model_npp(ds, grid, var=n, max_depth=max_depth).rename(g)
    ds, n = _first(datasets, _NPP2D["total"])
    if n is None:
        ds, n = _first(datasets, _NPP3D["total"])
    if n is not None:
        total = model_npp(ds, grid, var=n, max_depth=max_depth)
    elif out:
        total = sum(out.values())
    else:
        raise KeyError("no primary production (INTPP, TPP, INTPPPHYN/D, PPPHYN/D) in the datasets")
    res = xr.Dataset({"total": total.rename("total"), **out})
    for v in res.data_vars:
        res[v].attrs.update(units="mg C m-2 d-1", long_name=f"net primary production, {PFT_LABELS[v]}")
    res.attrs.update(variable="Net primary production", units="mg C m-2 d-1")
    return res


def circular_diff(a, b, period=12.0):
    """a − b on a circle of ``period`` (months): between −period/2 and +period/2."""
    return (a - b + period / 2) % period - period / 2


def _phen_numpy(x, threshold, min_valid):
    """x: (N, 12). Returns dict of (N,) arrays."""
    n = x.shape[0]
    nv = np.isfinite(x).sum(1)
    ok = nv >= min_valid
    x = np.where(np.isfinite(x), x, 0.0)
    x[~ok] = np.nan
    res = {k: np.full(n, np.nan) for k in ("peak", "start", "end", "duration", "amplitude", "max", "mean", "min")}
    if not ok.any():
        res["n_valid"] = nv
        return res
    xo = x[ok]
    idx = np.arange(xo.shape[0])
    mx, mn, mean = xo.max(1), xo.min(1), xo.mean(1)
    imax = xo.argmax(1)
    a, b, c = xo[idx, (imax - 1) % 12], xo[idx, imax], xo[idx, (imax + 1) % 12]
    den = a - 2 * b + c
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(den < 0, 0.5 * (a - c) / den, 0.0)
    peak = (imax + np.clip(delta, -0.5, 0.5)) % 12 + 1.0                   # 1.0 = mid-January
    thr = np.median(xo, 1) * (1 + threshold)
    above = xo > thr[:, None]
    # walk backwards / forwards from the peak while above the threshold
    nb = np.zeros(len(idx), int)
    nf = np.zeros(len(idx), int)
    go_b = np.ones(len(idx), bool)
    go_f = np.ones(len(idx), bool)
    for k in range(1, 12):
        go_b &= above[idx, (imax - k) % 12]
        nb += go_b
        go_f &= above[idx, (imax + k) % 12]
        nf += go_f
    full = (nb + nf) >= 11                                                   # above all year
    s = (imax - nb) % 12                                                     # first month above
    sb = (s - 1) % 12
    e = (imax + nf) % 12                                                     # last month above
    ea = (e + 1) % 12
    with np.errstate(invalid="ignore", divide="ignore"):
        fs = np.clip((thr - xo[idx, sb]) / (xo[idx, s] - xo[idx, sb]), 0, 1)
        fe = np.clip((xo[idx, e] - thr) / (xo[idx, e] - xo[idx, ea]), 0, 1)
    start = (sb + fs) % 12 + 1.0
    end = (e + fe) % 12 + 1.0
    dur = (end - start) % 12
    flat = mx <= mn                                                          # no seasonal cycle
    for arr in (start, end):
        arr[full | flat] = np.nan
    dur = np.where(full, 12.0, dur)
    dur[flat] = np.nan
    peak[flat] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        amp = np.where(mean > 0, (mx - mn) / mean, np.nan)
    for k, v in (("peak", peak), ("start", start), ("end", end), ("duration", dur), ("amplitude", amp),
                 ("max", mx), ("mean", mean), ("min", mn)):
        res[k][ok] = v
    res["n_valid"] = nv
    return res


def phenology(clim, threshold=0.05, min_valid=6):
    """Phenology metrics of a monthly climatology (dim ``month``, 12 values;
    a ``time`` axis is first turned into its monthly climatology). Returns a
    Dataset: ``peak``, ``start``, ``end`` (fractional months, 1.0 =
    mid-January), ``duration`` (months), ``amplitude`` ((max − min) / mean),
    ``max``, ``mean``, ``min``, ``n_valid`` (months with data). See the module
    documentation for the method."""
    if "month" not in clim.dims:
        if "time" not in clim.dims:
            raise ValueError("phenology needs a month or time dimension")
        from .diagnostics import climatology
        clim = climatology(clim)
    clim = clim.sortby("month")
    if clim.sizes["month"] != 12:
        raise ValueError(f"phenology needs 12 months, got {clim.sizes['month']}")
    other = [d for d in clim.dims if d != "month"]
    arr = np.asarray(clim.transpose(*other, "month").values, float).reshape(-1, 12)
    r = _phen_numpy(arr, threshold, min_valid)
    shape = [clim.sizes[d] for d in other]
    coords = {k: v for k, v in clim.coords.items() if "month" not in v.dims}
    units = {"peak": "month", "start": "month", "end": "month", "duration": "months", "amplitude": "1",
             "max": clim.attrs.get("units", ""), "mean": clim.attrs.get("units", ""),
             "min": clim.attrs.get("units", ""), "n_valid": "months"}
    ds = xr.Dataset({k: (other, v.reshape(shape), {"units": units[k]}) for k, v in r.items()}, coords=coords)
    ds.attrs.update(threshold=threshold, method="Siegel et al. (2002): median + threshold",
                    variable=clim.attrs.get("long_name", clim.name or ""))
    return ds


def _weights(da):
    if "lat" in da.dims:
        return np.cos(np.deg2rad(da["lat"])) * xr.ones_like(da)
    return None


def phenology_comparison(model, obs, grid=None, threshold=0.05, min_valid=6, mask_like_obs=True):
    """Phenology of the model against observations, on the observation grid.

    ``model``: monthly climatology on the native grid (or already on the
    observation grid); ``obs``: monthly climatology (``month``, lat, lon).
    ``mask_like_obs``: model months where the observations have no data are
    treated the same way (no bloom), so both see the same months. Returns a
    dict: ``model``, ``obs`` (phenology Datasets), ``diff`` (circular for
    months), ``stats`` (DataFrame: per metric, mean model − obs, mean
    absolute difference, fraction within ±1 month, correlation; cos-lat
    weighted)."""
    from .assessment import on_obs_grid
    on = on_obs_grid(model, grid, obs)
    if mask_like_obs:
        on = on.where(obs.notnull())
    pm = phenology(on, threshold, min_valid)
    po = phenology(obs, threshold, min_valid)
    both = pm.peak.notnull() & po.peak.notnull()
    diff = xr.Dataset({k: (circular_diff(pm[k], po[k]) if k in ("peak", "start", "end") else pm[k] - po[k])
                       for k in ("peak", "start", "end", "duration", "amplitude")}).where(both)
    w = np.cos(np.deg2rad(po["lat"])) * xr.ones_like(po.peak)
    rows = {}
    for k in ("peak", "start", "end", "duration", "amplitude"):
        d = diff[k]
        ok = d.notnull()
        ww = w.where(ok)
        tot = float(ww.sum())
        if tot == 0:
            continue
        a, b = pm[k].where(ok).values.ravel(), po[k].where(ok).values.ravel()
        m = np.isfinite(a) & np.isfinite(b)
        rows[k] = {"N": int(ok.sum()), "mean diff": float((d * ww).sum() / tot),
                   "mean |diff|": float((abs(d) * ww).sum() / tot),
                   "within ±1": float(ww.where(abs(d) <= 1).sum() / tot) if k != "amplitude" else np.nan,
                   "r": float(np.corrcoef(a[m], b[m])[0, 1]) if k in ("duration", "amplitude") and m.sum() > 2
                   else np.nan}
    stats = pd.DataFrame(rows).T
    return {"model": pm, "obs": po, "diff": diff, "stats": stats, "model_on_obs": on}


def _month_ticks(cb):
    cb.set_ticks(np.arange(1, 13))
    cb.set_ticklabels(list(_MONTHS))


def _metric_style(metric, diff=False):
    if diff:
        lim = {"peak": 6, "start": 6, "end": 6, "duration": 6, "amplitude": 2}[metric]
        return dict(cmap="RdBu_r", vmin=-lim, vmax=lim, extend="both")
    if metric in ("peak", "start", "end"):
        return dict(cmap="twilight_shifted", vmin=0.5, vmax=12.5, extend="neither")
    if metric == "duration":
        return dict(cmap="viridis", vmin=0, vmax=12, extend="neither")
    return dict(cmap="magma", vmin=0, vmax=3, extend="max")


def plot_phenology(phen, metric="peak", grid=None, ncols=3, titles=None, figsize=None, suptitle=None, **kwargs):
    """Maps of one phenology metric for several fields (e.g. the PFTs):
    ``phen`` a dict ``{name: phenology Dataset}`` (or one Dataset). Months
    use a cyclic colour map. Returns ``(fig, axes)``."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from .plotting import plot_map
    if isinstance(phen, xr.Dataset):
        phen = {"": phen}
    n = len(phen)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (5.6 * ncols, 3.6 * nrows + 0.5), squeeze=False,
                             subplot_kw={"projection": kwargs.pop("projection", None) or ccrs.Robinson()})
    style = _metric_style(metric)
    for ax, (name, ph) in zip(axes.ravel(), phen.items()):
        da = ph[metric] if isinstance(ph, xr.Dataset) else ph
        _, _, out = plot_map(da, ax=ax, robust=False, land_mask=kwargs.get("land_mask", grid),
                             title=(titles or {}).get(name, PFT_LABELS.get(name, name)),
                             cbar_label=f"{metric} ({da.attrs.get('units', '')})",
                             **style, **{k: v for k, v in kwargs.items() if k != "land_mask"})
        cb = getattr(out, "colorbar", None)
        if cb is not None and metric in ("peak", "start", "end"):
            _month_ticks(cb)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    if suptitle:
        fig.suptitle(suptitle, fontsize="large")
    fig.tight_layout()
    return fig, axes


def plot_phenology_comparison(cmp, metrics=("peak", "start", "duration"), model_label="model", obs_label="obs",
                              suptitle=None, figsize=None, **kwargs):
    """Model, observations and model − observations (circular for months)
    for each phenology metric of :func:`phenology_comparison`, one row per
    metric, statistics in the titles. Returns ``(fig, axes)``."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from .plotting import plot_map
    fig, axes = plt.subplots(len(metrics), 3, figsize=figsize or (17, 3.7 * len(metrics) + 0.5), squeeze=False,
                             subplot_kw={"projection": kwargs.pop("projection", None) or ccrs.Robinson()})
    st = cmp["stats"]
    for i, m in enumerate(metrics):
        for j, (da, lab, diff) in enumerate(((cmp["model"][m], model_label, False), (cmp["obs"][m], obs_label, False),
                                             (cmp["diff"][m], f"{model_label} − {obs_label}", True))):
            title = f"{lab}: {m}"
            if diff and m in st.index:
                r = st.loc[m]
                title += f"\nmean {r['mean diff']:+.1f}, |Δ| {r['mean |diff|']:.1f}" + (
                    f", {100 * r['within ±1']:.0f} % within ±1 month" if np.isfinite(r["within ±1"]) else "")
            _, _, out = plot_map(da, ax=axes[i, j], robust=False, title=title,
                                 cbar_label=f"{m} ({cmp['model'][m].attrs.get('units', '')})",
                                 **_metric_style(m, diff), **kwargs)
            cb = getattr(out, "colorbar", None)
            if cb is not None and not diff and m in ("peak", "start", "end"):
                _month_ticks(cb)
    if suptitle:
        fig.suptitle(suptitle, fontsize="large")
    fig.tight_layout()
    return fig, axes


def _band_means(da, grid, bands):
    lat = da["lat"]
    if "y" in da.dims and grid is not None:
        w = grid.area
    else:
        w = np.cos(np.deg2rad(lat)) * xr.ones_like(lat)
    out = {}
    hdims = [d for d in da.dims if d not in ("month", "time")]
    for name, (lo, hi) in bands.items():
        sel = (lat >= lo) & (lat < hi) if hi < 90 else (lat >= lo) & (lat <= hi)
        ww = w.where(sel & da.notnull())
        out[name] = (da * ww).sum(hdims) / ww.sum(hdims)
    return xr.concat(list(out.values()), dim="band").assign_coords(band=list(out))


def seasonal_cycles(fields, grid=None, bands=None, ref=None):
    """Mean seasonal cycles per latitude band: ``fields`` a dict ``{name:
    monthly climatology}`` (native ORCA fields need ``grid``; regular grids
    are cos(lat)-weighted). ``ref``: an observation climatology; each native
    field is then put on its grid and masked where it has no data (same
    places and months). Returns a Dataset (band, month), one variable per
    field."""
    from .assessment import on_obs_grid
    bands = bands or LAT_BANDS
    out = {}
    for name, da in fields.items():
        if "month" not in da.dims:
            from .diagnostics import climatology
            da = climatology(da)
        if ref is not None:
            da = on_obs_grid(da, grid, ref).where(ref.notnull())
        elif "y" in da.dims and "lat" not in da.coords and grid is not None:
            da = da.assign_coords(lon=grid.lon, lat=grid.lat)
        out[name] = _band_means(da, grid, bands)
    return xr.Dataset(out)


def plot_seasonal_cycles(model, obs=None, grid=None, bands=None, common=True, normalize=False, units="",
                         title=None, ncols=4, figsize=None, log=False):
    """Seasonal cycles per latitude band of the model, total and per group,
    and of the observations.

    ``model``: Dataset or dict of monthly climatologies (``total``, ``nano``,
    ``diatoms``, ``pico``: e.g. :func:`pft_npp` then
    :func:`pypisces.climatology`); ``obs``: dict ``{label: climatology}``.
    ``common``: the model on the grid and data coverage of the first
    observation product. ``normalize``: each curve divided by its annual mean
    (shape and timing only). Total in black, groups in colour, observations
    dashed grey. Returns ``(fig, axes, cycles)``."""
    import matplotlib.pyplot as plt
    bands = bands or LAT_BANDS
    mfields = dict(model.data_vars) if isinstance(model, xr.Dataset) else dict(model)
    obs = dict(obs or {})
    ref = next(iter(obs.values())) if (obs and common) else None
    cm = seasonal_cycles(mfields, grid, bands, ref=ref)
    co = seasonal_cycles(obs, None, bands) if obs else None
    n = len(bands)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (4.4 * ncols, 3.3 * nrows + 0.6), squeeze=False)
    greys = ["0.35", "0.6", "0.8"]

    def _norm(v):
        return v / v.mean("month") if normalize else v

    for ax, b in zip(axes.ravel(), bands):
        for name in cm.data_vars:
            v = _norm(cm[name].sel(band=b))
            ax.plot(v.month, v, color=PFT_COLORS.get(name, None), lw=2.6 if name == "total" else 1.6,
                    label=f"model {PFT_LABELS.get(name, name)}")
        if co is not None:
            for k, name in enumerate(co.data_vars):
                v = _norm(co[name].sel(band=b))
                ax.plot(v.month, v, color=greys[k % 3], lw=2.2, ls="--", label=name)
        ax.set_title(b, fontsize="medium")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(list(_MONTHS))
        if log:
            ax.set_yscale("log")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("/ annual mean" if normalize else units)
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 6), frameon=False, fontsize="small")
    if title:
        fig.suptitle(title + (" (model on the observed points and months)" if ref is not None else ""),
                     fontsize="large")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig, axes, {"model": cm, "obs": co}
