"""Time periods of model and observations: describe them, check their
overlap, and say so, so that every comparison states what was compared.

:func:`check_overlap` prints one line per comparison, e.g.::

    [GLODAP bottles] model: 2000-01 – 2008-12 (108 steps) | observations: 1972-03 – 2023-11 (1.2e+05 values)
                     | common: 2000-01 – 2008-12 (96 months)

and, when there is no common month, a :class:`NoOverlapWarning`: the caller
then skips the statistics of the common months, but time series are still
plotted, each over its own period (seasonal cycles over each own record).
"""
import warnings

import numpy as np
import pandas as pd

__all__ = ["time_values", "year_month", "describe_period", "check_overlap", "climatology_note", "obs_period_text",
           "align_months", "month_index"]


def time_values(x):
    """Datetimes (numpy datetime64[ns]) of a DataArray/Dataset ``time``
    coordinate, or of an array / Index of times; None if there is none
    (e.g. a climatology with a ``month`` dimension)."""
    if x is None:
        return None
    if hasattr(x, "dims") and hasattr(x, "coords"):
        if "time" not in x.coords and "time" not in getattr(x, "dims", ()):
            return None
        x = x["time"].values
    v = np.asarray(x).ravel()
    if v.size == 0:
        return v.astype("datetime64[ns]")
    if not np.issubdtype(v.dtype, np.datetime64):
        try:                                       # cftime (noleap...) -> nominal dates
            v = np.array([np.datetime64(f"{t.year:04d}-{t.month:02d}-{min(t.day, 28):02d}") for t in v])
        except AttributeError:
            v = pd.to_datetime(v).values
    return v.astype("datetime64[ns]")


def year_month(times):
    """Integer key year * 12 + month - 1 of each time (NaT -> -1)."""
    t = pd.DatetimeIndex(times)
    key = (t.year * 12 + t.month - 1).to_numpy(dtype=float)
    return np.where(np.isnan(key), -1, key).astype(np.int64)


def _fmt(key):
    return f"{key // 12:04d}-{key % 12 + 1:02d}"


def describe_period(x, unit="steps"):
    """'2000-01 – 2008-12 (108 steps)', or 'climatology (no dates)'."""
    t = time_values(x)
    if t is None:
        return "climatology (no dates)"
    t = t[~np.isnat(t)]
    if t.size == 0:
        return "no valid dates"
    k = year_month(t)
    n = t.size
    count = f"{n} {unit}" if n < 10000 else f"{n:.1e} {unit}"
    return f"{_fmt(k.min())} – {_fmt(k.max())} ({count})"


class NoOverlapWarning(UserWarning):
    """Model and observations share no month: statistics over common months are
    not computed; time series are still drawn, each over its own period."""


warnings.simplefilter("always", NoOverlapWarning)       # shown at every comparison, not once per session


def no_overlap(model, obs):
    """True when both have dates and share no month."""
    c = check_overlap(model, obs, verbose=False)
    return c is not None and c.size == 0


def check_overlap(model, obs, label="comparison", verbose=True):
    """Common months (year * 12 + month - 1 keys, sorted) of the model and the
    observations, printing both periods and the common one. ``model``,
    ``obs``: objects with a ``time`` coordinate, or arrays of times.

    Returns an empty array when they share no month, after a
    :class:`NoOverlapWarning`: callers then skip the statistics of the
    common months but still plot the time series. Returns None when either side
    has no dates (climatology): the comparison is by calendar month only,
    which is printed too."""
    tm, to = time_values(model), time_values(obs)
    pm, po = describe_period(model, "steps"), describe_period(obs, "values")
    if tm is None or to is None:
        if verbose:
            print(f"[{label}] model: {pm} | observations: {po} -> compared by calendar month only "
                  "(no year matching)")
        return None
    km = np.unique(year_month(tm[~np.isnat(tm)]))
    ko = np.unique(year_month(to[~np.isnat(to)]))
    common = np.intersect1d(km, ko)
    if verbose:
        if common.size:
            print(f"[{label}] model: {pm} | observations: {po} | common: {_fmt(common.min())} – "
                  f"{_fmt(common.max())} ({common.size} months)")
        else:
            warnings.warn(f"[{label}] model ({pm}) and observations ({po}) have no month in common: no statistics "
                          "over common months; the time series are plotted each over its own period",
                          NoOverlapWarning, stacklevel=2)
    return common


def climatology_note(label, model, obs_desc=None, verbose=True):
    """Print the periods of a comparison with a climatology (WOA, MLD atlases,
    GLODAP mapped...): the model period averaged vs the period the
    observational climatology represents."""
    if not isinstance(obs_desc, str):
        obs_desc = obs_period_text(obs_desc)
    if verbose:
        print(f"[{label}] model: {describe_period(model)} averaged | observations: {obs_desc}")


def obs_period_text(obs, default="climatology"):
    """Period an observational climatology represents, from its attributes
    (``time_coverage``, ``time_coverage_start``/``_end``), else ``default``."""
    a = getattr(obs, "attrs", {}) or {}
    if a.get("time_coverage"):
        return f"{default} {a['time_coverage']}"
    s, e = a.get("time_coverage_start"), a.get("time_coverage_end")
    if s and e:
        return f"{default} {str(s)[:4]}–{str(e)[:4]}"
    return default


def align_months(model, obs, label="comparison", verbose=True):
    """Model and observation series restricted to their common months and
    put on the same time stamps (the observation ones), so that they can be
    compared element by element. Several values in a month are averaged.
    Prints both periods (:func:`check_overlap`). Returns ``(None, None)``
    with a WARNING when they share no month; unchanged inputs when either
    has no dates (climatology)."""
    common = check_overlap(model, obs, label, verbose=verbose)
    if common is None:
        return model, obs
    if common.size == 0:
        return None, None

    def monthly(x):
        k = year_month(time_values(x))
        y = x.assign_coords(time=k)
        if np.unique(k).size < k.size:
            y = y.groupby("time").mean()
        return y.sel(time=common)
    stamps = pd.to_datetime({"year": common // 12, "month": common % 12 + 1, "day": 15}).values
    return monthly(model).assign_coords(time=stamps), monthly(obs).assign_coords(time=stamps)


def month_index(model_times, obs_times):
    """For each observation time, the index of the model time step of the
    same calendar year and month (the nearest one if the model has several
    in that month), or -1 if the model has none."""
    mt = time_values(model_times)
    ot = time_values(obs_times)
    order = np.argsort(mt, kind="stable")
    mts = mt[order]
    mk = year_month(mts)
    ok = year_month(ot)
    lo = np.searchsorted(mk, ok, side="left")
    hi = np.searchsorted(mk, ok, side="right")
    has = (hi > lo) & ~np.isnat(ot) & (ok >= 0)
    p = np.searchsorted(mts, ot)
    a = np.clip(p - 1, lo, np.maximum(hi - 1, lo))
    b = np.clip(p, lo, np.maximum(hi - 1, lo))
    a = np.clip(a, 0, max(mts.size - 1, 0))
    b = np.clip(b, 0, max(mts.size - 1, 0))
    if mts.size == 0:
        return np.full(ot.size, -1)
    best = np.where(np.abs(ot - mts[a]) <= np.abs(mts[b] - ot), a, b)
    return np.where(has, order[best], -1)
