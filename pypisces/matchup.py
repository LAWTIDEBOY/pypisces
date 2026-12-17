"""Match-ups between scattered observations and gridded model fields.

:func:`matchup` pairs each observation (lon, lat, depth, time) with the model
value at the same place and time:

* horizontal: nearest wet model cell (k-d tree on the unit sphere, built
  once per grid; points farther than ``max_dist_km`` are rejected);
* vertical: linear interpolation between the two model levels around the
  observation depth (or the nearest level); points below the local sea
  floor are rejected;
* time: the model month of a climatology, or the nearest model time step
  within ``time_tolerance``.

Everything is vectorised with NumPy: each model time step needed is read
once, and only at the points needed when the field is lazy (dask), so
hundreds of thousands of observations take seconds.

:func:`matchup_stats` gives N, Pearson r and p-value, Spearman ρ and
p-value, R², bias, RMSE, MAE, std ratio, ordinary least-squares and
reduced-major-axis (type II) regressions, in linear or log10 space, and
:func:`plot_matchup` draws the scatter plot with these statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .grid import lonlat_to_xyz, EARTH_RADIUS_KM


# --------------------------------------------------------------- location
class _Locator:
    """Nearest wet horizontal cell on an ORCA grid or a regular grid."""

    def __init__(self, model, grid=None):
        from scipy.spatial import cKDTree
        if grid is not None:
            self.ydim, self.xdim = "y", "x"
            lon2, lat2 = grid.lon.values, grid.lat.values
            wet = grid.mask2d.values.astype(bool)
            self.res_km = grid.nominal_resolution_km
            self.bottom_level = None
            if hasattr(grid, "ds") and "tmask" in grid.ds and "depth" in model.dims:
                tm = grid.ds["tmask"].values.astype(bool)                 # (z, y, x)
                self.kbot = tm.sum(axis=0) - 1                            # deepest wet level
                try:
                    self.floor = np.asarray(grid.bathymetry.values, float)  # sea-floor depth (m)
                except Exception:
                    self.floor = None
            else:
                self.kbot = None
                self.floor = None
        else:
            ydim = next(d for d in model.dims if d in ("lat", "latitude", "y"))
            xdim = next(d for d in model.dims if d in ("lon", "longitude", "x"))
            self.ydim, self.xdim = ydim, xdim
            lat1, lon1 = model[ydim].values.astype(float), model[xdim].values.astype(float)
            lon2, lat2 = np.meshgrid(lon1, lat1)
            first = model.isel({d: 0 for d in model.dims if d not in (ydim, xdim, "depth")})
            if "depth" in first.dims:
                valid = np.asarray(first.notnull().values)               # (z, y, x)
                valid = np.moveaxis(valid, first.dims.index("depth"), 0)
                wet = valid.any(axis=0)
                self.kbot = np.where(wet, valid.shape[0] - 1 - np.argmax(valid[::-1], axis=0), -1)
                # no bathymetry on a regular grid: the floor is half-way to the next (dry) level
                zl = np.asarray(first["depth"].values, float)
                zn = np.r_[zl, zl[-1] + (zl[-1] - zl[-2] if zl.size > 1 else zl[-1])]
                kb = np.clip(self.kbot, 0, None)
                self.floor = np.where(wet, 0.5 * (zn[kb] + zn[kb + 1]), 0.0)
            else:
                wet = np.asarray(first.notnull().values)
                self.kbot = None
            self.floor = getattr(self, "floor", None)
            dy = np.median(np.abs(np.diff(lat1))) if lat1.size > 1 else 1.0
            self.res_km = float(dy) * 111.2
        self.shape = lon2.shape
        self.index = np.flatnonzero(wet.ravel())
        if self.index.size == 0:
            raise ValueError("no wet model cell")
        self.lon, self.lat = lon2, lat2
        self.tree = cKDTree(lonlat_to_xyz(lon2.ravel()[self.index], lat2.ravel()[self.index]))

    def query(self, lon, lat):
        d, k = self.tree.query(lonlat_to_xyz(lon, lat))
        j, i = np.unravel_index(self.index[k], self.shape)
        return j, i, 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(d / 2, 0, 1))


_LOCATORS = {}


def _locator(model, grid):
    key = (id(grid), model.sizes.get("depth")) if grid is not None else None
    if key is not None and key in _LOCATORS:
        return _LOCATORS[key]
    loc = _Locator(model, grid)
    if key is not None:
        _LOCATORS.clear()                                                 # keep the last grid only
        _LOCATORS[key] = loc
    return loc


# ----------------------------------------------------------------- engine
def _as_array(x, data, n=None):
    if x is None:
        return None
    if isinstance(x, str):
        if data is None:
            raise ValueError(f"{x!r} is a column name but no data= DataFrame was given")
        x = data[x]
    return np.asarray(x)


def matchup(model, grid=None, lon=None, lat=None, depth=None, time=None, obs=None, data=None,
            max_dist_km=None, vertical="linear", time_tolerance=None, below_bottom="reject",
            aggregate=None, keep=None, time_match="month", label="match-up", verbose=True):
    """Match observations with a model field.

    Parameters
    ----------
    model : DataArray with horizontal dims ``(y, x)`` (ORCA, give ``grid``)
        or ``(lat, lon)`` (regular grid, ``grid=None``), and optionally
        ``depth`` and ``time`` (time series) or ``month`` (climatology).
        Land/missing values must be NaN (``open_nemo(grid=...)`` does it).
    grid : :class:`~pypisces.ORCAGrid` for ORCA fields.
    lon, lat, depth, time, obs : arrays, or column names of ``data``.
        ``depth`` in m (positive down); omitted for 2-D fields. ``time``:
        datetimes (needed if the model has ``time`` or ``month``). ``obs``:
        the observed values (optional; without it only the model values are
        returned).
    data : pandas DataFrame holding the columns named above.
    max_dist_km : reject points farther from the nearest wet model cell
        (default 1.5 x the model resolution).
    vertical : "linear" (interpolation between the levels around the
        observation; above the first level: first level; between the
        deepest wet level and the sea floor: deepest wet level) or
        "nearest".
    time_match : with a ``time`` dim: "month" (default) pairs each
        observation with the nearest model time step of the same calendar
        year and month (others are rejected, reason "no model time");
        "tolerance" uses ``time_tolerance`` only.
    time_tolerance : with ``time_match="tolerance"``, reject observations
        farther than this from the nearest model time step (e.g. "16D");
        default: half the median model time step.
    label, verbose : the model and observation periods and their common
        months are printed as ``[label] ...``; with no month in common a
        WARNING is printed and every point is rejected (``n_matched`` = 0).
    below_bottom : "reject" (NaN) or "nearest" (deepest wet level) for
        observations deeper than the local model sea floor (bathymetry of
        the grid; on a regular grid, half-way below the deepest valid level).
    aggregate : None, or "cell" to average the observations falling in the
        same model cell, level and time step (one match-up per model value,
        which avoids giving weight to densely sampled cells).
    keep : extra columns of ``data`` to carry into the result.

    Returns
    -------
    pandas DataFrame with ``obs``, ``model``, the observation coordinates,
    ``dist_km`` (to the model cell), ``j``, ``i``, ``k`` (nearest level),
    ``model_time`` (or ``model_month`` for a climatology) and ``n_obs`` (1, or the number averaged), one row per
    observation (or per model cell with ``aggregate="cell"``); rejected
    points have ``model`` NaN and a ``reason``.
    """
    lon = _as_array(lon, data).astype(float)
    lat = _as_array(lat, data).astype(float)
    n = lon.size
    z = _as_array(depth, data)
    z = None if z is None else z.astype(float)
    t = _as_array(time, data)
    ov = _as_array(obs, data)
    loc = _locator(model, grid)
    ydim, xdim = loc.ydim, loc.xdim
    base = model.drop_vars([c for c in model.coords if c not in model.dims], errors="ignore")

    reason = np.full(n, "", dtype=object)
    j, i, dist = loc.query(lon, lat)
    max_dist_km = 1.5 * loc.res_km if max_dist_km is None else max_dist_km
    far = ~(dist <= max_dist_km)
    reason[far] = "too far"

    # ---- time index
    tdim = "time" if "time" in base.dims else "month" if "month" in base.dims else None
    model_time = np.full(n, np.datetime64("NaT", "ns"), "datetime64[ns]")
    if tdim is None:
        tidx = np.zeros(n, int)
    else:
        if t is None:
            raise ValueError(f"the model has a {tdim!r} dimension: give the observation times (time=)")
        tt = pd.to_datetime(t).values.astype("datetime64[ns]")
        from .periods import check_overlap
        common = check_overlap(base if tdim == "time" else None, tt, label, verbose=verbose)
        if tdim == "month":
            months = base["month"].values.astype(int)
            pos = {m: k for k, m in enumerate(months)}
            om = pd.DatetimeIndex(tt).month.values
            tidx = np.array([pos.get(m, -1) for m in om])
            reason[(tidx < 0) & (reason == "")] = "month not in model"
        else:
            mt = base["time"].values.astype("datetime64[ns]")
            order = np.argsort(mt)
            mts = mt[order]
            p = np.clip(np.searchsorted(mts, tt), 1, max(mts.size - 1, 1))
            if mts.size == 1:
                best = np.zeros(n, int)
            else:
                left = np.abs(tt - mts[p - 1]) <= np.abs(mts[p] - tt)
                best = np.where(left, p - 1, p)
            tidx = order[best]
            gap = np.abs(tt - mt[tidx])
            if time_tolerance is None:
                step = np.median(np.diff(mts)) if mts.size > 1 else np.timedelta64(31, "D")
                tol = step / 2 + np.timedelta64(1, "D")
            else:
                tol = pd.Timedelta(time_tolerance).to_timedelta64()
            bad = (gap > tol) | np.isnat(tt)
            if time_match == "month":                     # the model step of the same calendar year and month
                from .periods import month_index
                tidx = month_index(mt, tt)
                bad = tidx < 0
            reason[bad & (reason == "")] = "no model time"
            tidx = np.where(bad, -1, tidx)
            model_time = np.where(tidx >= 0, mt[np.clip(tidx, 0, None)], np.datetime64("NaT", "ns"))

    # ---- vertical index and weights
    has_z = "depth" in base.dims
    if has_z:
        if z is None:
            raise ValueError("the model has a depth dimension: give the observation depths (depth=)")
        zl = base["depth"].values.astype(float)
        nz = zl.size
        k1 = np.clip(np.searchsorted(zl, z), 0, nz - 1)
        k0 = np.clip(k1 - 1, 0, nz - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(k1 > k0, (z - zl[k0]) / (zl[k1] - zl[k0]), 0.0)
        w = np.clip(np.where(z <= zl[0], 0.0, w), 0.0, 1.0)
        if vertical == "nearest":
            k0 = np.where(w > 0.5, k1, k0)
            w = np.zeros(n)
        knear = np.where(w > 0.5, k1, k0)
        if loc.kbot is not None:
            kb = loc.kbot[j, i]
            # between the deepest wet level and the sea floor: deepest wet level (no extrapolation)
            low = np.where(w > 0, k1, k0) > kb
            k0 = np.where(low, kb, k0)
            k1 = np.where(low, kb, k1)
            w = np.where(low, 0.0, w)
            knear = np.where(low, kb, knear)
            floor = loc.floor[j, i] if loc.floor is not None else zl[np.clip(kb, 0, None)]
            under = z > floor + 1e-6
            if below_bottom != "nearest":
                reason[under & (reason == "")] = "below sea floor"
        bad_z = ~np.isfinite(z)
        reason[bad_z & (reason == "")] = "no depth"
    else:
        k0 = k1 = knear = np.zeros(n, int)
        w = np.zeros(n)

    # ---- gather: one read per needed time step
    ok = reason == ""
    val = np.full(n, np.nan)
    dims_needed = [d for d in (tdim, "depth", ydim, xdim) if d is not None and (d != "depth" or has_z)]
    extra = [d for d in base.dims if d not in dims_needed]
    if extra:
        raise ValueError(f"unexpected model dimensions {extra}: select them first")
    field = base.transpose(*dims_needed)
    lazy = hasattr(field.data, "dask")
    for tk in (np.unique(tidx[ok]) if tdim is not None else [None]):
        sel = ok & ((tidx == tk) if tk is not None else True)
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            continue
        block = field.isel({tdim: int(tk)}) if tk is not None else field
        if lazy:     # read only the needed columns of this time step
            jj, ii = j[idx], i[idx]
            cols = np.unique(np.ravel_multi_index((jj, ii), loc.shape), return_inverse=True)
            cj, ci = np.unravel_index(cols[0], loc.shape)
            sub = block.isel({ydim: xr.DataArray(cj, dims="p"), xdim: xr.DataArray(ci, dims="p")}).values
            inv = cols[1]
            if has_z:            # sub: (depth, p)
                v0, v1 = sub[k0[idx], inv], sub[k1[idx], inv]
            else:
                v0 = v1 = sub[inv]
        else:
            arr = np.asarray(block.values)
            if has_z:
                v0, v1 = arr[k0[idx], j[idx], i[idx]], arr[k1[idx], j[idx], i[idx]]
            else:
                v0 = v1 = arr[j[idx], i[idx]]
        ww = w[idx]
        # one missing level: use the other one (e.g. just above a partial cell)
        v = np.where(np.isnan(v1) | (ww == 0), v0, np.where(np.isnan(v0), v1, v0 * (1 - ww) + v1 * ww))
        val[idx] = v
    reason[ok & np.isnan(val)] = "model NaN"

    out = pd.DataFrame({"lon": lon, "lat": lat})
    if z is not None:
        out["depth"] = z
    if t is not None:
        out["time"] = pd.to_datetime(t)
    if ov is not None:
        out["obs"] = ov.astype(float)
    out["model"] = val
    out["dist_km"] = dist
    out["j"], out["i"] = j, i
    out["k"] = knear
    out["model_lon"] = loc.lon[j, i]
    out["model_lat"] = loc.lat[j, i]
    if tdim == "time":
        out["model_time"] = model_time
    elif tdim == "month":
        out["model_month"] = np.where(tidx >= 0, base["month"].values[np.clip(tidx, 0, None)], -1)
    out["tidx"] = tidx
    out["reason"] = reason
    out["n_obs"] = 1
    if keep:
        for c in ([keep] if isinstance(keep, str) else keep):
            out[c] = np.asarray(data[c])
    if aggregate == "cell":
        good = out[out["reason"] == ""]
        keys = ["tidx", "k", "j", "i"]
        num = good.select_dtypes("number").columns.difference(keys + ["n_obs"])
        agg = {c: "mean" for c in num}
        agg["n_obs"] = "sum"
        if "time" in good:
            agg["time"] = "first"
        if "model_time" in good:
            agg["model_time"] = "first"
        out = good.groupby(keys, as_index=False).agg(agg)
        out["reason"] = ""
    elif aggregate is not None:
        raise ValueError("aggregate must be None or 'cell'")
    out.attrs.update(model_name=str(model.name), units=model.attrs.get("units", ""),
                     n_input=n, n_matched=int((out["reason"] == "").sum()))
    return out


# -------------------------------------------------------------- statistics
def points_from_grid(da, name="value"):
    """The non-missing values of a gridded observation field (e.g. SOCAT
    monthly fCO2 on ``time, lat, lon``) as scattered points: a DataFrame
    with ``lon``, ``lat`` (and ``time``, ``depth`` if present) and ``name``,
    one row per valid cell, to pass to :func:`matchup` (``data=``)."""
    s = da.rename(name).to_dataframe()[[name]].dropna().reset_index()
    return s[[c for c in ("lon", "lat", "depth", "time") if c in s.columns] + [name]]


def matchup_stats(model=None, obs=None, log=False, data=None):
    """Statistics of match-ups (``model`` against ``obs``).

    ``model``/``obs``: arrays, or a :func:`matchup` DataFrame as ``data``
    (or as the first argument). ``log=True``: on log10 values (only
    positive pairs). Returns a dict: ``n``, ``pearson_r``, ``pearson_p``,
    ``r2``, ``spearman_rho``, ``spearman_p``, ``bias`` (mean model − obs),
    ``rmse``, ``mae``, ``mean_obs``, ``mean_model``, ``std_ratio``, OLS
    ``slope``/``intercept`` (with ``slope_stderr``), reduced-major-axis
    ``rma_slope``/``rma_intercept``, and ``nrmse`` (RMSE / std obs). In
    log space, ``bias`` is the mean log10 ratio and ``ratio_geomean`` =
    10**bias the geometric-mean model/obs ratio; ``within_factor_2`` is the
    fraction of pairs within a factor of 2.

    Note: p-values assume independent pairs; match-ups close in space and
    time are not, so the p-values are optimistic (``aggregate="cell"`` in
    :func:`matchup` reduces the duplication).
    """
    from scipy import stats as ss
    if isinstance(model, pd.DataFrame):
        data, model = model, None
    if data is not None:
        ok = data["reason"] == "" if "reason" in data else np.ones(len(data), bool)
        model, obs = data.loc[ok, "model"].values, data.loc[ok, "obs"].values
    x, y = np.asarray(obs, float), np.asarray(model, float)
    m = np.isfinite(x) & np.isfinite(y)
    if log:
        m &= (x > 0) & (y > 0)
    x, y = x[m], y[m]
    res = {"n": int(x.size), "log10": bool(log)}
    if log:
        res["within_factor_2"] = float(np.mean(np.abs(np.log10(y / x)) <= np.log10(2))) if x.size else np.nan
        x, y = np.log10(x), np.log10(y)
    if x.size < 3:
        return {**res, **{k: np.nan for k in ("pearson_r", "pearson_p", "r2", "spearman_rho", "spearman_p", "bias",
                                              "rmse", "mae", "std_ratio", "slope", "intercept")}}
    pr = ss.pearsonr(x, y) if np.std(x) > 0 and np.std(y) > 0 else (np.nan, np.nan)
    sr = ss.spearmanr(x, y)
    lr = ss.linregress(x, y) if np.std(x) > 0 else None
    sx, sy = np.std(x), np.std(y)
    r = float(pr[0])
    res.update(
        pearson_r=r, pearson_p=float(pr[1]), r2=r * r if np.isfinite(r) else np.nan,
        spearman_rho=float(sr[0]), spearman_p=float(sr[1]),
        mean_obs=float(x.mean()), mean_model=float(y.mean()), bias=float((y - x).mean()),
        rmse=float(np.sqrt(np.mean((y - x) ** 2))), mae=float(np.mean(np.abs(y - x))),
        std_ratio=float(sy / sx) if sx > 0 else np.nan, nrmse=float(np.sqrt(np.mean((y - x) ** 2)) / sx) if sx > 0 else np.nan,
        slope=float(lr.slope) if lr else np.nan, intercept=float(lr.intercept) if lr else np.nan,
        slope_stderr=float(lr.stderr) if lr else np.nan,
        rma_slope=float(np.sign(r) * sy / sx) if sx > 0 and np.isfinite(r) else np.nan)
    res["rma_intercept"] = float(y.mean() - res["rma_slope"] * x.mean()) if np.isfinite(res["rma_slope"]) else np.nan
    if log:
        res["ratio_geomean"] = float(10 ** res["bias"])
    return res


def _fmt_p(p):
    if not np.isfinite(p):
        return "n/a"
    return "< 1e-300" if p == 0 else (f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}")


def plot_matchup(data=None, model=None, obs=None, log=False, color_by=None, kind="auto", ax=None, fig=None,
                 figsize=(6.2, 6), units=None, title=None, regression="rma", ratio_lines=(2,), cmap=None,
                 gridsize=60, stats_loc="upper left", s=12, alpha=0.6, label_obs="observations", label_model="model",
                 **scatter_kwargs):
    """Model-vs-observation scatter plot with statistics.

    ``data``: a :func:`matchup` DataFrame (or give ``model`` and ``obs``
    arrays). ``log=True``: log10-log10 axes, statistics on log10 values,
    and dashed factor-of-``ratio_lines`` lines. ``color_by``: a column name
    or array (e.g. "depth") to colour the points; ``kind``: "scatter",
    "hexbin" (point density) or "auto" (hexbin above 20 000 points without
    ``color_by``). ``regression``: "rma" (reduced major axis, symmetric in
    model and obs), "ols" or None. The box shows N, Pearson r and p,
    Spearman ρ and p, bias, RMSE and the regression. Returns
    ``(fig, ax, stats)``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from .plotting import get_fig_ax
    if data is not None:
        ok = (data["reason"] == "") if "reason" in data else np.ones(len(data), bool)
        d = data.loc[ok]
        x, y = d["obs"].values.astype(float), d["model"].values.astype(float)
        c = d[color_by].values if isinstance(color_by, str) else (None if color_by is None else np.asarray(color_by)[ok])
        units = units if units is not None else data.attrs.get("units", "")
    else:
        x, y = np.asarray(obs, float), np.asarray(model, float)
        c = None if color_by is None else np.asarray(color_by)
    m = np.isfinite(x) & np.isfinite(y)
    if log:
        m &= (x > 0) & (y > 0)
    if c is not None:
        c = np.asarray(c)[m]
        if np.issubdtype(c.dtype, np.datetime64):
            c = pd.DatetimeIndex(c).year + (pd.DatetimeIndex(c).dayofyear - 1) / 365.25
    x, y = x[m], y[m]
    if x.size == 0:
        print("plot_matchup: no matched pair (no common time, place or depth): nothing plotted.")
        return None
    st = matchup_stats(y, x, log=log)
    fig, ax = get_fig_ax(ax, fig, figsize)
    if kind == "auto":
        kind = "hexbin" if (x.size > 20000 and c is None) else "scatter"
    if kind == "hexbin":
        hb = ax.hexbin(x, y, gridsize=gridsize, xscale="log" if log else "linear", yscale="log" if log else "linear",
                       bins="log", cmap=cmap or "viridis", mincnt=1)
        plt.colorbar(hb, ax=ax, shrink=0.8, label="number of match-ups")
    else:
        sc = ax.scatter(x, y, c=c if c is not None else "tab:blue", s=s, alpha=alpha, cmap=cmap or "viridis_r",
                        edgecolors="none", **scatter_kwargs)
        if c is not None:
            clab = {"depth": "depth [m]", "time": "year", "model_time": "year", "dist_km": "distance [km]",
                    "lat": "latitude [°N]", "lon": "longitude [°E]"}.get(color_by, color_by) \
                if isinstance(color_by, str) else ""
            plt.colorbar(sc, ax=ax, shrink=0.8, label=clab)
    if x.size:
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        if log:
            lo, hi = lo / 1.3, hi * 1.3
        else:
            pad = 0.04 * (hi - lo if hi > lo else 1)
            lo, hi = lo - pad, hi + pad
        line = np.geomspace(lo, hi, 50) if log else np.linspace(lo, hi, 50)
        ax.plot(line, line, color="k", lw=1.5, label="1:1")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            for f in ratio_lines or ():
                ax.plot(line, line * f, color="0.4", lw=1.2, ls="--")
                ax.plot(line, line / f, color="0.4", lw=1.2, ls="--", label=f"factor {f:g}" if f == ratio_lines[0] else None)
        if regression and np.isfinite(st.get("slope", np.nan)):
            a, b = (st["rma_slope"], st["rma_intercept"]) if regression == "rma" else (st["slope"], st["intercept"])
            xx = np.log10(line) if log else line
            yy = a * xx + b
            ax.plot(line, 10 ** yy if log else yy, color="tab:red", lw=2.2, label=f"{regression.upper()} fit")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    u = f" [{units}]" if units else ""
    ax.set_xlabel(f"{label_obs}{u}")
    ax.set_ylabel(f"{label_model}{u}")
    sp = "log10 " if log else ""
    lines = [f"N = {st['n']}",
             f"Pearson r = {st['pearson_r']:.3f} (p {_fmt_p(st['pearson_p'])})",
             f"Spearman ρ = {st['spearman_rho']:.3f} (p {_fmt_p(st['spearman_p'])})"]
    if log:
        lines += [f"bias (log10) = {st['bias']:+.3f}  (×{st['ratio_geomean']:.2f})",
                  f"RMSE (log10) = {st['rmse']:.3f}", f"within ×2: {100 * st['within_factor_2']:.0f} %"]
    else:
        lines += [f"bias = {st['bias']:+.3g}{(' ' + units) if units else ''}", f"RMSE = {st['rmse']:.3g}",
                  f"std ratio = {st['std_ratio']:.2f}"]
    if regression and np.isfinite(st.get("slope", np.nan)):
        a, b = (st["rma_slope"], st["rma_intercept"]) if regression == "rma" else (st["slope"], st["intercept"])
        lines.append(f"{regression.upper()}: {sp}y = {a:.2f} {sp}x {b:+.2g}")
    ax.text(0.03 if "left" in stats_loc else 0.97, 0.97 if "upper" in stats_loc else 0.03, "\n".join(lines),
            transform=ax.transAxes, ha="left" if "left" in stats_loc else "right",
            va="top" if "upper" in stats_loc else "bottom", fontsize="small",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    ax.legend(loc="lower right" if "upper" in stats_loc else "upper right", fontsize="small")
    ax.grid(alpha=0.25, which="both")
    if title:
        ax.set_title(title)
    return fig, ax, st
