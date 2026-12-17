"""
Taylor diagrams (Taylor 2001, JGR 106, D7, 7183-7192) comparing one or
several models (and one or several variables) against observations.

A Taylor diagram shows, for each model field m compared with a reference
(observed) field r on the same points, the standard deviation σ_m (radius),
the Pearson correlation R (angle, θ = arccos R) and therefore the centred
RMS difference E' (distance to the reference point), since

    E'^2 = σ_m^2 + σ_r^2 - 2 σ_m σ_r R.

All statistics are weighted (cell areas / volumes) and computed on the
points where both fields are valid. With ``normalized=True`` the standard
deviations and E' are divided by σ_r, so several variables can share one
diagram (reference point at 1).
"""
from __future__ import annotations

import numpy as np
import xarray as xr


# ---------------------------------------------------------------- statistics
def _weights(ref, weights, grid, dims):
    if isinstance(weights, xr.DataArray):
        return weights
    if weights in (None, "none"):
        return xr.ones_like(ref, dtype=float)
    from .diagnostics import area_weights, volume_weights
    if weights == "area":
        return area_weights(ref, grid)
    if weights == "volume":
        return volume_weights(ref, grid) if "depth" in ref.dims else area_weights(ref, grid)
    raise ValueError("weights must be 'area', 'volume', None or a DataArray")


def taylor_stats(model, ref, weights="area", grid=None, dims=None, region=None):
    """Weighted Taylor statistics of ``model`` against ``ref``.

    Parameters
    ----------
    model, ref : DataArray on the same grid (e.g. model regridded with
        :func:`regrid_like` onto WOA, or two runs on the ORCA grid).
    weights : "area" (default), "volume", None or a DataArray. On a regular
        grid use ``grid=None`` (cos(lat) areas); on the ORCA grid pass ``grid``.
    dims : dims pooled in the statistics (default: all dims of ``ref``,
        e.g. ``("depth", "lat", "lon")``). Leave ``time`` out of ``dims`` to get
        one point per time step.
    region : boolean mask to restrict the comparison.

    Returns
    -------
    Dataset with ``std``, ``std_ref``, ``corr``, ``crmse`` (centred RMS
    difference), ``rmse``, ``bias``, the normalised ``std_n`` and
    ``crmse_n`` and ``n`` (number of points).
    """
    model, ref = xr.align(model, ref, join="inner")
    dims = list(ref.dims) if dims is None else list(dims)
    w = _weights(ref, weights, grid, dims)
    valid = model.notnull() & ref.notnull() & (w > 0)
    if region is not None:
        valid = valid & region
    w = w.where(valid, 0.0)
    sw = w.sum(dims)
    m, r = model.where(valid).fillna(0), ref.where(valid).fillna(0)
    mm, rm = (m * w).sum(dims) / sw, (r * w).sum(dims) / sw
    dm, dr = (m - mm).where(valid, 0), (r - rm).where(valid, 0)
    vm, vr = (w * dm**2).sum(dims) / sw, (w * dr**2).sum(dims) / sw
    cov = (w * dm * dr).sum(dims) / sw
    std, std_ref = np.sqrt(vm), np.sqrt(vr)
    corr = cov / (std * std_ref)
    crmse = np.sqrt((w * (dm - dr) ** 2).sum(dims) / sw)
    return xr.Dataset({
        "std": std, "std_ref": std_ref, "corr": corr, "crmse": crmse,
        "rmse": np.sqrt((w * (m - r).where(valid, 0) ** 2).sum(dims) / sw),
        "bias": mm - rm, "std_n": std / std_ref, "crmse_n": crmse / std_ref,
        "n": valid.sum(dims),
    }).compute()            # a few numbers: computed together (one pass over dask data), safe for .item()/to_pandas


# ------------------------------------------------------------------ diagram
class TaylorDiagram:
    """Taylor diagram on a polar matplotlib axes.

    Parameters
    ----------
    std_ref : standard deviation of the reference (1 when normalised).
    ax : existing axes to draw into (a plain axes is replaced by a polar
        one at the same position), or
    fig, rect : figure and subplot spec (e.g. 111 or 122). Default: new figure.
    smax : maximum radius, in units of ``std_ref`` (default 1.65).
    negative : show negative correlations (half circle).
    ref_label : legend label of the reference point.
    """

    def __init__(self, std_ref=1.0, fig=None, rect=111, smax=1.65, negative=False, ref_label="Observations",
                 normalized=True, units="", rms_levels=None, title=None, ax=None, figsize=None):
        import matplotlib.pyplot as plt

        from .plotting import get_fig_ax

        self.std_ref = std_ref
        figsize = figsize or ((8, 7) if not negative else (11, 6.5))
        if ax is None and fig is not None and rect != 111:
            ax = fig.add_subplot(rect)
        self.fig, ax = get_fig_ax(ax, fig, figsize, polar=True)   # plain axes -> polar, same position
        self.ax = ax
        self.smax = smax * std_ref
        tmax = np.pi if negative else np.pi / 2
        ax.set_thetamin(0)
        ax.set_thetamax(np.degrees(tmax))
        ax.set_rlim(0, self.smax)
        # correlation ticks on the arc
        c = np.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0])
        if negative:
            c = np.concatenate([-c[:0:-1], c])
        ax.set_thetagrids(np.degrees(np.arccos(c)), labels=[f"{v:g}" for v in c], fontsize="small")
        ax.grid(alpha=0.35, ls=":")
        ax.tick_params(axis="y", labelsize="small")
        ylab = "Normalized standard deviation" if normalized else f"Standard deviation {units}".strip()
        ax.set_xlabel(ylab, fontsize="medium", labelpad=18)
        ax.text(np.radians(45 if not negative else 90), self.smax * 1.12, "Correlation", fontsize="medium",
                ha="center", va="center", rotation=-45 if not negative else 0)
        # reference point and arc
        t = np.linspace(0, tmax, 200)
        ax.plot(t, np.full_like(t, std_ref), "k--", lw=1.2)
        ax.plot([0], [std_ref], "k*", ms=13, label=ref_label, zorder=10, clip_on=False)
        self.add_rms_contours(rms_levels)
        if title:
            ax.set_title(title, pad=25)
        self.samples = []

    def add_rms_contours(self, levels=None, color="tab:green"):
        """Centred-RMS-difference isolines around the reference point."""
        ax = self.ax
        tmax = np.radians(ax.get_thetamax())
        r, t = np.meshgrid(np.linspace(0, self.smax, 200), np.linspace(0, tmax, 200))
        rms = np.sqrt(self.std_ref**2 + r**2 - 2 * self.std_ref * r * np.cos(t))
        if levels is None:
            levels = np.arange(0.25, 2.0, 0.25) * self.std_ref
        cs = ax.contour(t, r, rms, levels=levels, colors=color, linewidths=1.0, alpha=0.7)
        ax.clabel(cs, fontsize="small", fmt="%.2g")
        ax.plot([], [], color=color, lw=1.1, label="centred RMS diff.")
        return cs

    def add_sample(self, std, corr, label=None, marker="o", color=None, size=11, annotate=None, **kwargs):
        """Add a model point (std in the same units as ``std_ref``)."""
        std, corr = float(std), float(corr)
        theta = np.arccos(np.clip(corr, -1, 1))
        (line,) = self.ax.plot(theta, std, marker=marker, ms=size, ls="", color=color, label=label,
                               mec="k", mew=0.5, clip_on=False, zorder=11, **kwargs)
        if annotate:
            self.ax.annotate(annotate, (theta, std), xytext=(5, 5), textcoords="offset points", fontsize="small")
        if std > self.smax:
            self.ax.set_rlim(0, std * 1.1)
        self.samples.append(line)
        return line

    def legend(self, **kwargs):
        """Legend to the right of a standalone diagram, below it when the
        diagram is a subplot of a larger figure (so it does not cover the
        neighbouring panel)."""
        alone = len([a for a in self.fig.axes if a.get_label() != "<colorbar>"]) == 1
        if alone:
            kwargs.setdefault("loc", "upper right")
            kwargs.setdefault("bbox_to_anchor", (1.32, 1.08))
        else:
            n = len(self.ax.get_legend_handles_labels()[0])
            kwargs.setdefault("loc", "upper center")
            kwargs.setdefault("bbox_to_anchor", (0.5, -0.17))
            kwargs.setdefault("ncol", min(3, max(1, (n + 3) // 4)))
        kwargs.setdefault("fontsize", "medium")
        kwargs.setdefault("numpoints", 1)
        return self.ax.legend(**kwargs)


_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "p", "h", "*"]


def taylor_diagram(models, ref, weights="area", grid=None, dims=None, region=None, normalized=True,
                   fig=None, rect=111, negative=None, title=None, ref_label="Observations", legend=True,
                   annotate=False, markers=None, colors=None, units=None, ax=None):
    """Taylor diagram of one or several models against observations.

    Parameters
    ----------
    models :
        * a DataArray (one model, one variable),
        * a dict ``{model_name: DataArray}`` (several models, one variable),
        * a dict ``{model_name: {var_name: DataArray}}`` (several models and
          variables; ``ref`` is then ``{var_name: DataArray}``; colours
          distinguish variables and markers distinguish models).
    ref : DataArray, or dict of DataArrays per variable.
    weights, grid, dims, region : see :func:`taylor_stats`.
    normalized : divide by the reference std (required for several variables).
    negative : show negative correlations (default: only if one occurs).
    ax / fig, rect : draw into an existing axes (subplot) or figure; default: new figure.

    Returns
    -------
    fig, TaylorDiagram, stats (Dataset with dims ``model`` [, ``variable``]).
    """
    import matplotlib.pyplot as plt

    if isinstance(models, xr.DataArray):
        models = {models.name or "model": models}
    multivar = isinstance(ref, dict)
    if multivar:
        normalized = True
        models = {m: (v if isinstance(v, dict) else {next(iter(ref)): v}) for m, v in models.items()}
        variables = list(ref)
    else:
        models = {m: {"_": v} for m, v in models.items()}
        ref = {"_": ref}
        variables = ["_"]
    names = list(models)
    rows = []
    for m in names:
        rows.append(xr.concat([taylor_stats(models[m][v], ref[v], weights, grid, dims, region)
                               if v in models[m] else _empty_stats() for v in variables], dim="variable"))
    stats = xr.concat(rows, dim="model").assign_coords(model=names, variable=variables)
    if not multivar:
        stats = stats.isel(variable=0, drop=True)
    extra = [d for d in stats["corr"].dims if d not in ("model", "variable")]
    if extra:
        raise ValueError(f"statistics still have dims {extra}: include them in `dims` or select one value")

    std_ref = 1.0 if normalized else float(stats["std_ref"].max())
    smax = max(1.65, float(np.nanmax(stats["std_n"])) * 1.1) if normalized else \
        max(1.65, float(np.nanmax(stats["std"])) / std_ref * 1.1)
    if negative is None:
        negative = bool((stats["corr"] < 0).any())
    if units is None:
        units = "" if multivar else f"[{next(iter(ref.values())).attrs.get('units', '')}]"
    dia = TaylorDiagram(std_ref=std_ref, fig=fig, rect=rect, smax=smax, negative=negative, ref_label=ref_label,
                        normalized=normalized, units=units, title=title, ax=ax)
    markers = markers or _MARKERS
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(names):
        for j, v in enumerate(variables):
            s = stats.sel(model=m, variable=v) if multivar else stats.sel(model=m)
            if not np.isfinite(float(s["corr"])):
                continue
            std = float(s["std_n"]) if normalized else float(s["std"])
            k = j if multivar else i              # colour per variable (multi-var) or per model
            key = v if multivar else m
            if isinstance(colors, dict):
                col = colors.get(key, cmap(k % 10))
            elif colors:
                col = colors[k]
            else:
                col = cmap(k % 10)
            lab = f"{m} – {v}" if multivar else m
            mk = markers[i % len(markers)]
            dia.add_sample(std, float(s["corr"]), label=lab, marker=mk, color=col,
                           annotate=(str(i + 1) if annotate else None))
    if legend:
        dia.legend()
    return dia.fig, dia, stats


def _empty_stats():
    nan = xr.DataArray(np.nan)
    return xr.Dataset({k: nan for k in ("std", "std_ref", "corr", "crmse", "rmse", "bias", "std_n", "crmse_n")}
                      | {"n": xr.DataArray(0)})
