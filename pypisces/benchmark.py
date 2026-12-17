"""
Multi-model benchmarking against one observational dataset (e.g. WOA), with
spatio-temporal statistics summarised in a heat map ("portrait plot",
Gleckler et al. 2008, JGR 113, D06104).

Statistics are computed on the observation grid (regrid each model first,
e.g. with :func:`pypisces.regrid_like`), on the points where model and
observations are both valid, in one or several *modes*:

==============  ==============================================================
``"space"``     time-mean fields compared over space (area/volume weighted)
``"time"``      domain-mean time series (e.g. seasonal cycle) compared over time
``"time_local"`` statistics over time at each grid point, then area/volume-
                weighted mean of the metric maps (local seasonal-cycle skill)
``"spacetime"`` all points and time steps pooled
==============  ==============================================================

Metrics (``metrics=``): ``corr``, ``std_n`` (std ratio), ``crmse_n`` (centred
RMS difference / obs std of the mode, as in a Taylor diagram), ``nrmse`` and
``nbias`` (RMSE and bias divided by the space-time std of the observations,
the same scale in every mode), ``rmse``, ``crmse``, ``bias``, ``mae``,
``std``, ``std_ref``.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from .taylor import _weights, taylor_stats

DEFAULT_METRICS = ("corr", "std_n", "crmse_n", "nrmse", "nbias")
ALL_METRICS = ("corr", "std_n", "crmse_n", "nrmse", "nbias", "rmse", "crmse", "bias", "mae", "std", "std_ref")
MODES = ("space", "time", "time_local", "spacetime")

#: how each metric is turned into an error (lower = better) for colouring
ERROR_OF = {
    "corr": lambda v: 1 - v,
    "std_n": lambda v: np.abs(np.log(v)),
    "crmse_n": lambda v: v, "nrmse": lambda v: v, "rmse": lambda v: v, "crmse": lambda v: v, "mae": lambda v: v,
    "nbias": np.abs, "bias": np.abs,
}


def _time_dim(da, time_dim):
    if time_dim is not None:
        return time_dim
    for d in ("time", "month", "season", "year"):
        if d in da.dims:
            return d
    return None


def _metrics(model, ref, w, dims, metrics, norm):
    st = taylor_stats(model, ref, weights=w, dims=dims)
    out = {}
    for m in metrics:
        if m in st:
            out[m] = st[m]
        elif m == "nrmse":
            out[m] = st["rmse"] / norm
        elif m == "nbias":
            out[m] = st["bias"] / norm
        elif m == "mae":
            mm, rr = xr.align(model, ref, join="inner")
            valid = mm.notnull() & rr.notnull()
            ww = (w if isinstance(w, xr.DataArray) else xr.ones_like(rr, dtype=float)).where(valid, 0)
            out[m] = (np.abs(mm - rr).where(valid, 0) * ww).sum(dims) / ww.sum(dims)
        else:
            raise ValueError(f"unknown metric {m!r}; choose from {ALL_METRICS}")
    return xr.Dataset(out)


def benchmark_one(model, ref, metrics=DEFAULT_METRICS, modes=("space", "time", "spacetime"), weights="area",
                  grid=None, time_dim=None, region=None):
    """Statistics of one model field against the observations, for each
    mode. Returns a DataArray with dims ``(mode, metric)``."""
    model, ref = xr.align(model, ref, join="inner")
    td = _time_dim(ref, time_dim)
    if region is not None:
        model, ref = model.where(region), ref.where(region)
    # use only points valid in both, so all modes compare the same data
    valid = model.notnull() & ref.notnull()
    model, ref = model.where(valid), ref.where(valid)
    space = [d for d in ref.dims if d != td]
    w = _weights(ref.isel({td: 0}, drop=True) if td else ref, weights, grid, space)
    wb = w.broadcast_like(ref).where(valid, 0)
    rm = (ref.fillna(0) * wb).sum() / wb.sum()
    norm = float(np.sqrt((((ref - rm).fillna(0)) ** 2 * wb).sum() / wb.sum()))   # space-time obs std
    res = []
    for mode in modes:
        if td is None and mode != "space":
            raise ValueError(f"mode {mode!r} needs a time dimension in the observations")
        if mode == "space":
            m = model.mean(td) if td else model
            o = ref.mean(td) if td else ref
            r = _metrics(m, o, w, space, metrics, norm)
        elif mode == "time":
            ws = w.where(valid.all(td), 0) if td else w           # same points at every time step
            m = (model * ws).sum(space) / ws.sum(space)
            o = (ref * ws).sum(space) / ws.sum(space)
            r = _metrics(m, o, None, [td], metrics, norm)
        elif mode == "time_local":
            loc = _metrics(model, ref, None, [td], metrics, norm)  # metric maps
            # points without temporal variability in the observations have no defined
            # correlation / std ratio: excluded
            varies = ref.std(td) > 1e-3 * norm
            loc = loc.where(varies & np.isfinite(loc.to_array()).all("variable"))
            r = xr.Dataset({k: v.weighted(w.where(v.notnull(), 0).fillna(0)).mean(space) for k, v in loc.items()})
        elif mode == "spacetime":
            r = _metrics(model, ref, w.broadcast_like(ref), list(ref.dims), metrics, norm)
        else:
            raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
        res.append(r.to_array("metric"))
    return xr.concat(res, dim="mode").assign_coords(mode=list(modes))


def benchmark(models, obs, metrics=DEFAULT_METRICS, modes=("space", "time", "spacetime"), weights="area",
              grid=None, time_dim=None, regions=None):
    """Benchmark several models (and variables) against observations.

    Parameters
    ----------
    models : ``{model: DataArray}`` (one variable, ``obs`` a DataArray) or
        ``{model: {variable: DataArray}}`` (``obs`` a dict ``{variable: DataArray}``),
        every field on the grid of its observations, with a time-like dim
        (``time``, ``month``...) for the temporal modes.
    obs : DataArray or dict of DataArrays.
    metrics, modes : see the module documentation.
    weights : "area" (cos(lat) / grid areas), "volume", None or a DataArray.
    regions : optional ``{name: boolean mask}`` or a :class:`RegionMask` on
        the observation grid: adds a ``region`` dimension.

    Returns
    -------
    DataArray ``score`` with dims ``(model, variable, [region,] mode, metric)``
    (``.to_dataframe()`` for a table, :func:`plot_benchmark` for the heat map).
    """
    from .regions import RegionMask

    single = not isinstance(obs, dict)
    if single:
        name = obs.name or "variable"
        obs = {name: obs}
        models = {m: {name: v} for m, v in models.items()}
    if isinstance(regions, RegionMask):
        regions = {r: regions.mask(r) for r in regions.regions}
    out = []
    for mname, fields in models.items():
        per_var = []
        for var, ref in obs.items():
            if var not in fields:
                continue
            if regions:
                r = xr.concat([benchmark_one(fields[var], ref, metrics, modes, weights, grid, time_dim, region=msk)
                               for msk in regions.values()], dim="region").assign_coords(region=list(regions))
            else:
                r = benchmark_one(fields[var], ref, metrics, modes, weights, grid, time_dim)
            per_var.append(r.expand_dims(variable=[var]))
        out.append(xr.concat(per_var, dim="variable").expand_dims(model=[mname]))
    score = xr.concat(out, dim="model").rename("score")
    order = ["model", "variable"] + (["region"] if regions else []) + ["mode", "metric"]
    return score.transpose(*order).compute()   # a small table: computed (one pass over dask data)


def relative_error(score, reference="median"):
    """Error of each model relative to the multi-model median (or mean) of
    the same row: (E - E_ref) / E_ref, where E is the metric turned into an
    error (``1 - corr``, ``|log std_n|``, ``|bias|``, RMSE...). Negative =
    better than the typical model."""
    score = score.compute()                  # small table; may arrive lazy (dask)
    err = xr.concat([xr.apply_ufunc(ERROR_OF.get(str(m), lambda v: v * np.nan), score.sel(metric=m))
                     for m in score["metric"].values], dim="metric").assign_coords(metric=score["metric"])
    ref = err.median("model") if reference == "median" else err.mean("model")
    return ((err - ref) / np.abs(ref).where(np.abs(ref) > 0)).transpose(*score.dims)


def rank_models(score):
    """Rank of each model (1 = best) in every row, from the metric errors."""
    score = score.compute()                  # small table; may arrive lazy (dask)
    err = xr.concat([xr.apply_ufunc(ERROR_OF.get(str(m), lambda v: v * np.nan), score.sel(metric=m))
                     for m in score["metric"].values], dim="metric").assign_coords(metric=score["metric"])
    from scipy.stats import rankdata

    def _rank(a):  # ties share the best rank ("min" method); NaN last
        return rankdata(np.where(np.isfinite(a), np.round(a, 12), np.inf), method="min", axis=-1).astype(float)

    r = xr.apply_ufunc(_rank, err, input_core_dims=[["model"]], output_core_dims=[["model"]])
    return r.where(err.notnull()).transpose(*score.dims)


def _labels(values):
    return [" | ".join(str(x) for x in (v if isinstance(v, tuple) else (v,))) for v in values]


def plot_benchmark(score, color="relative", rows=None, cols=None, annotate=True, fmt="{:.2f}", ax=None, fig=None,
                   cmap=None, vmax=None, title=None, figsize=None, fontsize="small", group_lines=True, colorbar=True):
    """Heat map (portrait plot) of benchmark scores.

    Parameters
    ----------
    score : DataArray from :func:`benchmark`.
    color : "relative" (error relative to the multi-model median of the
        row, diverging colours, blue = better), "rank" (1 = best) or
        "value" (raw values, normalised per row).
    cols : dim or list of dims along the columns. Default: ``("mode",
        "model")`` (models grouped by mode, with a header per mode) when
        there are several modes, else ``"model"``.
    rows : dims stacked into the rows (default: all the others, e.g.
        variable | metric).
    annotate : write the metric values in the cells.

    Returns ``fig, ax`` (``ax=`` / ``fig=`` to draw into an existing figure).
    """
    from .plotting import get_fig_ax

    if cols is None:
        by_mode = "mode" in score.dims and score.sizes["mode"] > 1 and "mode" not in (rows or ())
        cols = ["mode", "model"] if by_mode else ["model"]
    cols = [cols] if isinstance(cols, str) else list(cols)
    keep = set(rows or ()) | set(cols)
    score = score.squeeze([d for d in score.dims if score.sizes[d] == 1 and d not in keep], drop=True)
    rows = list(rows) if rows is not None else [d for d in score.dims if d not in cols]
    if color == "relative":
        c = relative_error(score)
        cmap = cmap or "RdBu_r"
        vmax = vmax or 0.5
        vmin, clabel = -vmax, "error relative to the multi-model median\n(blue = better, red = worse)"
    elif color == "rank":
        c = rank_models(score)
        cmap = cmap or "RdYlGn_r"
        vmin, vmax, clabel = 1, score.sizes["model"], "rank (1 = best)"
    elif color == "value":
        lo, hi = score.min("model"), score.max("model")
        c = (score - lo) / (hi - lo).where(hi > lo)
        cmap = cmap or "viridis"
        vmin, vmax, clabel = 0, 1, "value normalised per row (0 = min, 1 = max)"
    else:
        raise ValueError("color must be 'relative', 'rank' or 'value'")
    st = score.stack(row=rows, col=cols).transpose("row", "col")
    ct = c.stack(row=rows, col=cols).transpose("row", "col")
    nr, nc = st.shape
    figsize = figsize or (3.0 + 0.75 * nc, 1.6 + 0.3 * nr)
    fig, ax = get_fig_ax(ax, fig, figsize)
    from matplotlib.font_manager import FontProperties
    fontsize = FontProperties(size=fontsize).get_size_in_points()    # "small", 9... -> points
    im = ax.imshow(ct.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.grid(False, which="major")
    colv = list(st["col"].values)
    ax.set_xticks(range(nc))
    ax.set_xticklabels([str(v[-1]) if isinstance(v, tuple) else str(v) for v in colv], rotation=40, ha="left",
                       fontsize=fontsize)
    ax.xaxis.tick_top()
    ax.set_yticks(range(nr))
    ax.set_yticklabels(_labels(st["row"].values), fontsize=fontsize)
    if annotate:
        for i in range(nr):
            for j in range(nc):
                v = st.values[i, j]
                if np.isfinite(v):
                    cv = ct.values[i, j]
                    dark = np.isfinite(cv) and abs((cv - vmin) / (vmax - vmin) - 0.5) > 0.35
                    txt = fmt.format(v) if abs(v) < 1e3 else f"{v:.1e}".replace("e+0", "e").replace("e+", "e")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize - 1,
                            color="white" if dark else "black")
    if group_lines:
        rowv = list(st["row"].values)
        if len(rows) > 1:
            for i in range(1, nr):
                if rowv[i][0] != rowv[i - 1][0]:
                    ax.axhline(i - 0.5, color="k", lw=1.8)
        if len(cols) > 1:  # vertical separators and a header per group (e.g. per mode)
            starts = [0] + [j for j in range(1, nc) if colv[j][0] != colv[j - 1][0]]
            for j in starts[1:]:
                ax.axvline(j - 0.5, color="k", lw=2.2)
            for k, j0 in enumerate(starts):
                j1 = starts[k + 1] if k + 1 < len(starts) else nc
                # header below the matrix (the top holds the model names)
                ax.annotate(str(colv[j0][0]), xy=((j0 + j1 - 1) / 2, nr - 0.5), xycoords="data", xytext=(0, -5),
                            textcoords="offset points", ha="center", va="top", fontsize=fontsize + 2,
                            fontweight="bold", annotation_clip=False)
    ax.set_xticks(np.arange(-0.5, nc), minor=True)
    ax.set_yticks(np.arange(-0.5, nr), minor=True)
    ax.grid(which="minor", color="white", lw=1.2, ls="-", alpha=1)
    ax.tick_params(which="minor", length=0)
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=min(1.0, 10 / max(nr, 1) + 0.3), pad=0.02, label=clabel)
    ax.set_title(title or "Multi-model benchmark", pad=10 + 4.5 * max(len(str(v[-1] if isinstance(v, tuple) else v))
                                                                     for v in colv))
    return fig, ax


def benchmark_table(score, cols="model"):
    """pandas DataFrame of the scores (rows = other dims, columns = models)."""
    return score.to_series().unstack(cols)
