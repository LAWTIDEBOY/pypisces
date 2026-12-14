"""
Weighted statistics kernels shared by all pypisces reductions.

Available statistics (``stat=`` argument of every reduction):

==============  ===========================================================
``"mean"``      weighted mean  sum(w x) / sum(w)
``"integral"``  weighted sum   sum(w x)  (area/volume/thickness integral; NaN if no valid value)
``"sum"``       plain (unweighted) sum of the valid values
``"std"``       weighted standard deviation (population, ddof=0)
``"var"``       weighted variance (population, ddof=0)
``"rms"``       weighted root mean square  sqrt(sum(w x^2) / sum(w))
``"min"``       minimum over the valid cells
``"max"``       maximum over the valid cells
``"median"``    weighted median
``"qNN"``       weighted quantile, NN in percent: ``"q10"``, ``"q90"``, ``"q2.5"``
``"count"``     number of valid cells
``"weight"``    sum of the weights of the valid cells (area m2, volume m3...)
==============  ===========================================================

Weights are the cell areas, volumes or thicknesses; cells with zero weight
(land, outside the region or depth layer) or NaN values are ignored.
Weighted quantiles interpolate linearly between the weighted mid-points
of the sorted values (equivalent to the "hazen" method for equal weights).

Pass a single statistic to get a DataArray, or a list to get a Dataset with
one variable per statistic.
"""
from __future__ import annotations

import numpy as np
import xarray as xr
from scipy import sparse

BASIC_STATS = ("mean", "integral", "sum", "std", "var", "rms", "min", "max", "median", "count", "weight")


def parse_stats(stat):
    """Normalise ``stat`` to (list of names, single?)."""
    single = isinstance(stat, str)
    stats = [stat] if single else list(stat)
    for s in stats:
        if s not in BASIC_STATS and _quantile_of(s) is None:
            raise ValueError(f"unknown statistic {s!r}; choose from {BASIC_STATS} or 'qNN' (e.g. 'q90')")
    return stats, single


def _quantile_of(s):
    if s == "median":
        return 0.5
    if isinstance(s, str) and len(s) > 1 and s[0] in "qp":
        try:
            q = float(s[1:]) / 100
        except ValueError:
            return None
        return q if 0 <= q <= 1 else None
    return None


# ------------------------------------------------------------- kernels
def axis_stats(v, w, stats):
    """Statistics of each row of v (L, N) with weights w (L, N)."""
    valid = np.isfinite(v) & (w > 0)
    wv = np.where(valid, w, 0.0)
    vv = np.where(valid, v, 0.0)
    sw = wv.sum(1)
    cnt = valid.sum(1)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        swx = (wv * vv).sum(1)
        mean = swx / sw
        need_var = any(s in ("std", "var") for s in stats)
        if need_var:
            var = (wv * (vv - np.where(valid, mean[:, None], 0.0)) ** 2).sum(1) / sw
        for s in stats:
            if s == "mean":
                r = mean
            elif s == "integral":
                r = swx
            elif s == "sum":
                r = vv.sum(1)
            elif s == "var":
                r = var
            elif s == "std":
                r = np.sqrt(var)
            elif s == "rms":
                r = np.sqrt((wv * vv**2).sum(1) / sw)
            elif s == "min":
                r = np.where(valid, v, np.inf).min(1)
            elif s == "max":
                r = np.where(valid, v, -np.inf).max(1)
            elif s == "count":
                r = cnt.astype(float)
            elif s == "weight":
                r = sw
            else:
                r = _axis_quantile(v, wv, valid, sw, _quantile_of(s))
            if s not in ("count", "weight"):                  # nothing valid -> NaN (also sums/integrals)
                r = np.where(cnt > 0, r, np.nan)
            out[s] = r
    return out


def _axis_quantile(v, wv, valid, sw, q):
    order = np.argsort(np.where(valid, v, np.inf), axis=1)
    vs = np.take_along_axis(v, order, 1)
    ws = np.take_along_axis(wv, order, 1)
    p = (np.cumsum(ws, 1) - ws / 2) / sw[:, None]
    p = np.where(ws > 0, p, np.inf)                      # invalid entries are sorted last
    n = valid.sum(1)
    k = (p < q).sum(1)                                   # first index with p >= q
    hi = np.clip(k, 0, np.maximum(n - 1, 0))
    lo = np.clip(k - 1, 0, np.maximum(n - 1, 0))
    r = np.arange(v.shape[0])
    plo, phi = p[r, lo], p[r, hi]
    vlo, vhi = vs[r, lo], vs[r, hi]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(phi > plo, (q - plo) / (phi - plo), 0.0)
    return vlo + np.clip(f, 0, 1) * (vhi - vlo)


def _indicator(group, nb):
    """Sparse (nb, N) matrix summing the columns of each group."""
    group = np.asarray(group).ravel()
    inc = group >= 0
    return sparse.csr_matrix((np.ones(inc.sum()), (group[inc], np.flatnonzero(inc))), shape=(nb, group.size))


def group_stats(v, w, group, nb, stats, S=None):
    """Statistics of v (L, N) in ``nb`` groups (group index per column,
    -1 = excluded). Returns dict of (L, nb) arrays. ``S``: the matrix of
    :func:`_indicator` (built once by the callers that loop over blocks)."""
    group = np.asarray(group).ravel()
    inc = group >= 0
    if S is None:
        S = _indicator(group, nb)
    valid = np.isfinite(v) & (w > 0) & inc[None]
    wv = np.where(valid, w, 0.0)
    vv = np.where(valid, v, 0.0)

    def gsum(x):
        return np.asarray(S @ x.T).T

    sw = gsum(wv)
    cnt = gsum(valid.astype(float))
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        swx = gsum(wv * vv)
        mean = swx / sw
        if any(s in ("std", "var") for s in stats):
            gi = np.where(inc, group, 0)
            dev = np.where(valid, vv - mean[:, gi], 0.0)
            var = gsum(wv * dev**2) / sw
        mm = None
        for s in stats:
            if s == "mean":
                r = mean
            elif s == "integral":
                r = swx
            elif s == "sum":
                r = gsum(vv)
            elif s == "var":
                r = var
            elif s == "std":
                r = np.sqrt(var)
            elif s == "rms":
                r = np.sqrt(gsum(wv * vv**2) / sw)
            elif s in ("min", "max"):
                mm = mm or _group_minmax(v, valid, group, nb)
                r = mm[s]
            elif s == "count":
                r = cnt
            elif s == "weight":
                r = sw
            else:
                r = _group_quantile(v, wv, valid, group, nb, sw, _quantile_of(s))
            if s not in ("count", "weight"):                  # nothing valid -> NaN (also sums/integrals)
                r = np.where(cnt > 0, r, np.nan)
            out[s] = r
    return out


def _group_minmax(v, valid, group, nb):
    inc = group >= 0
    perm = np.flatnonzero(inc)[np.argsort(group[inc], kind="stable")]
    gs = group[perm]
    present = np.unique(gs)
    starts = np.searchsorted(gs, present)
    res = {}
    for s, fill, fn in (("min", np.inf, np.minimum), ("max", -np.inf, np.maximum)):
        x = np.where(valid, v, fill)[:, perm]
        r = np.full((v.shape[0], nb), np.nan)
        if present.size:
            red = fn.reduceat(x, starts, axis=1)
            r[:, present] = np.where(np.isfinite(red), red, np.nan)
        res[s] = r
    return res


def _group_quantile(v, wv, valid, group, nb, sw, q):
    out = np.full((v.shape[0], nb), np.nan)
    for row in range(v.shape[0]):
        m = valid[row]
        if not m.any():
            continue
        x, g, ww = v[row, m], group[m], wv[row, m]
        o = np.lexsort((x, g))
        x, g, ww = x[o], g[o], ww[o]
        cw = np.cumsum(ww)
        cnt = np.bincount(g, minlength=nb)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        base = np.concatenate([[0.0], cw])[start][g]          # cumulative weight before each group
        p = (cw - base - ww / 2) / sw[row, g]
        key = g + p
        present = np.flatnonzero(cnt)
        pos = np.searchsorted(key, present + q)
        lo = np.clip(pos - 1, start[present], start[present] + cnt[present] - 1)
        hi = np.clip(pos, start[present], start[present] + cnt[present] - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(p[hi] > p[lo], (q - p[lo]) / (p[hi] - p[lo]), 0.0)
        out[row, present] = x[lo] + np.clip(f, 0, 1) * (x[hi] - x[lo])
    return out


# ------------------------------------------------------ block iteration
#: Elements of the (rows, cells) block processed at once by the reductions:
#: bounds the memory of the temporaries (~10 arrays of this size, float64).
BLOCK_ELEMENTS = 2 ** 22


def _blocks(v, w, ncore):
    """Yield (row slice, v block, w block) as 2-D float64 arrays (rows, cells)
    for v (..., core) and weights w broadcastable to v, without ever
    broadcasting the weights over all rows (e.g. over time)."""
    v = np.asarray(v)
    w = np.asarray(w)
    lead, core = v.shape[:v.ndim - ncore], v.shape[v.ndim - ncore:]
    n = int(np.prod(core))
    L = int(np.prod(lead)) if lead else 1
    v2 = v.reshape(L, n)
    w = w.reshape((1,) * (v.ndim - w.ndim) + w.shape)
    wlead, wcore = w.shape[:len(lead)], w.shape[len(lead):]
    if wcore != core:                               # weights broadcast over the core dims too (rare)
        w = np.broadcast_to(w, wlead + core)
    w2 = np.ascontiguousarray(w).reshape(int(np.prod(wlead)) if wlead else 1, n)
    rows = np.broadcast_to(np.arange(w2.shape[0]).reshape(wlead), lead).ravel() if lead else np.zeros(1, int)
    step = max(1, BLOCK_ELEMENTS // max(n, 1))
    for a in range(0, L, step):
        b = min(L, a + step)
        r = rows[a:b]
        wb = w2[r[0]:r[0] + 1] if (r == r[0]).all() else w2[r]
        yield slice(a, b), np.asarray(v2[a:b], float), np.broadcast_to(np.asarray(wb, float), (b - a, n))


def _blocked(fun, v, w, ncore, stats, lead_shape_out):
    """Run ``fun(vblock, wblock) -> {stat: (rows, ...)}`` over row blocks and
    stack the results."""
    parts = {s: [] for s in stats}
    for _, vb, wb in _blocks(v, w, ncore):
        res = fun(vb, wb)
        for s in stats:
            parts[s].append(res[s])
    return {s: np.concatenate(parts[s], axis=0) for s in stats}


# ------------------------------------------------------ xarray wrappers
def _finish(results, stats, single, da, weight_units):
    units = da.attrs.get("units")
    lname = da.attrs.get("long_name", da.name or "")
    arrays = {}
    for s, r in zip(stats, results):
        attrs = {"long_name": f"{s} of {lname}".strip(), "statistic": s}
        if s in ("count",):
            attrs["units"] = "1"
        elif s == "weight":
            attrs["units"] = weight_units
        elif units:
            attrs["units"] = {"var": f"({units})^2", "integral": f"{units} {weight_units}"}.get(s, units)
        arrays[s] = r.assign_attrs(attrs)
    if single:
        return arrays[stats[0]].rename(da.name)
    return xr.Dataset(arrays)


def reduce_axes(da, weights, dims, stat="mean", weight_units=""):
    """Weighted statistic(s) of ``da`` over ``dims`` (all cells pooled)."""
    stats, single = parse_stats(stat)
    dims = list(dims)
    weights = weights.fillna(0.0)

    def f(v, w):
        lead = v.shape[:-len(dims)]
        res = _blocked(lambda vb, wb: axis_stats(vb, wb, stats), v, w, len(dims), stats, lead)
        out = tuple(res[s].reshape(lead) for s in stats)
        return out if len(out) > 1 else out[0]

    res = xr.apply_ufunc(f, da, weights, input_core_dims=[dims, dims], output_core_dims=[[]] * len(stats),
                         dask="parallelized", output_dtypes=[float] * len(stats),
                         dask_gufunc_kwargs={"allow_rechunk": True})
    res = res if isinstance(res, tuple) else (res,)
    return _finish(res, stats, single, da, weight_units)


def reduce_groups(da, weights, dims, group, nb, out_dims, out_shape, out_coords, stat="mean", weight_units=""):
    """Weighted statistic(s) of ``da`` over ``dims`` in ``nb`` groups.

    ``group`` is an int array with the shape of ``dims`` (-1 = excluded);
    the ``nb`` results are reshaped to ``out_shape`` with dims ``out_dims``.
    """
    stats, single = parse_stats(stat)
    dims = list(dims)
    weights = weights.fillna(0.0)
    group = np.asarray(group)

    S = _indicator(group, nb)

    def f(v, w):
        lead = v.shape[:-len(dims)]
        res = _blocked(lambda vb, wb: group_stats(vb, wb, group, nb, stats, S=S), v, w, len(dims), stats, lead)
        out = tuple(res[s].reshape(lead + tuple(out_shape)) for s in stats)
        return out if len(out) > 1 else out[0]

    res = xr.apply_ufunc(f, da, weights, input_core_dims=[dims, dims], output_core_dims=[list(out_dims)] * len(stats),
                         dask="parallelized", output_dtypes=[float] * len(stats),
                         dask_gufunc_kwargs={"output_sizes": dict(zip(out_dims, out_shape)), "allow_rechunk": True})
    res = res if isinstance(res, tuple) else (res,)
    res = tuple(r.assign_coords(out_coords) for r in res)
    return _finish(res, stats, single, da, weight_units)
