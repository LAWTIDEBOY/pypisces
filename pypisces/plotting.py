"""
Plotting helpers: maps (native curvilinear or regular grids), vertical
sections, profiles, Hovmoller diagrams, time series, model-obs panels.

Every function accepts an optional ``ax`` and returns ``(fig, ax)`` (plus the
mappable when relevant) so plots can be combined into custom figures.
"""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:  # pragma: no cover
    ccrs = None


#: Readable defaults for every pypisces figure (matplotlib rcParams), applied
#: when pypisces is imported: larger fonts, thicker lines and axes, longer
#: ticks, light dashed grids. :func:`set_style` changes or removes them.
STYLE = {
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "figure.titlesize": 15,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11, "legend.title_fontsize": 11,
    "lines.linewidth": 2.0, "lines.markersize": 6, "patch.linewidth": 1.2, "hatch.linewidth": 1.2,
    "axes.linewidth": 1.3, "axes.titlepad": 8, "axes.labelpad": 5,
    "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3, "xtick.minor.width": 1.0, "ytick.minor.width": 1.0,
    "xtick.major.pad": 5, "ytick.major.pad": 5,
    "grid.linewidth": 0.9, "grid.linestyle": "--", "grid.color": "0.55", "grid.alpha": 0.45,
    "legend.frameon": True, "legend.framealpha": 0.85, "legend.handlelength": 2.4,
    "errorbar.capsize": 3, "contour.linewidth": 1.2,
}
#: rcParams set by the style that also scale with ``scale`` (sizes in points)
_SCALED = ("font.size", "axes.titlesize", "axes.labelsize", "figure.titlesize", "xtick.labelsize", "ytick.labelsize",
           "legend.fontsize", "legend.title_fontsize", "lines.linewidth", "lines.markersize", "axes.linewidth",
           "xtick.major.size", "ytick.major.size", "xtick.minor.size", "ytick.minor.size", "xtick.major.width",
           "ytick.major.width", "xtick.minor.width", "ytick.minor.width", "grid.linewidth", "patch.linewidth",
           "contour.linewidth")
_MPL_DEFAULTS = {}


def set_style(style="pypisces", scale=1.0, grid=True, **rc):
    """Style of the figures (matplotlib rcParams, for the whole session).

    * ``style="pypisces"`` (applied at import): :data:`STYLE`, i.e. 13 pt
      text, 2 pt lines, longer and thicker ticks; ``grid=True`` also draws a
      light dashed grid on every x-y plot (maps, colour bars and Taylor
      diagrams keep their own);
    * ``style="matplotlib"`` (or None/False): back to the matplotlib values;
    * ``scale``: multiplies the font sizes, line widths and tick sizes, e.g.
      1.2 for talks, 0.85 for dense multi-panel figures;
    * ``rc``: other rcParams, with "." written "__" (``axes__titlesize=16``).

    Import pypisces with the environment variable ``PYPISCES_STYLE=matplotlib``
    to keep the matplotlib defaults.
    """
    import matplotlib as mpl
    if not _MPL_DEFAULTS:
        _MPL_DEFAULTS.update({k: mpl.rcParams[k] for k in list(STYLE) + ["axes.grid", "axes.grid.which"]})
    if style in (None, False, "matplotlib", "default", "none"):
        mpl.rcParams.update(_MPL_DEFAULTS)
    elif style == "pypisces":
        new = {k: (v * scale if k in _SCALED else v) for k, v in STYLE.items()}
        new.update({"axes.grid": bool(grid), "axes.grid.which": "major"})
        mpl.rcParams.update(new)
    else:
        raise ValueError("style must be 'pypisces' or 'matplotlib'")
    mpl.rcParams.update({k.replace("__", "."): v for k, v in rc.items()})


def _no_grid(ax):
    """Remove the style grid from axes that are not x-y plots (maps, colour
    bars, polar axes)."""
    try:
        ax.grid(False)
    except Exception:  # noqa: BLE001
        pass


def _replace_axes(ax, fig, projection):
    spec = ax.get_subplotspec()
    pos = ax.get_position()
    ax.remove()
    return fig.add_subplot(spec, projection=projection) if spec is not None else fig.add_axes(pos, projection=projection)


def get_fig_ax(ax=None, fig=None, figsize=None, projection=None, polar=False):
    """Return ``(fig, ax)`` for a plot.

    * ``ax=None, fig=None``: a new figure with a single axes;
    * ``ax=None, fig=Figure``: a single new axes filling that figure;
    * ``ax=Axes``: draw into it (subplot of an existing figure). If the plot
      needs a map (cartopy ``projection``) or a ``polar`` axes and ``ax`` is a
      plain axes, it is replaced in place by one of the right kind at the
      same position (same ``SubplotSpec``), so ``plt.subplots`` grids can mix
      maps, sections, profiles, T-S and Taylor diagrams.
    """
    kind = "polar" if polar else projection
    if ax is None:
        if fig is None:
            fig = plt.figure(figsize=figsize)
        return fig, fig.add_subplot(111, projection=kind)
    fig = fig or ax.figure
    if kind is None:
        return fig, ax
    if polar:
        ok = ax.name == "polar"
    else:  # any cartopy GeoAxes is kept (with its own projection)
        ok = ccrs is not None and isinstance(getattr(ax, "projection", None), ccrs.Projection)
    if ok:
        return fig, ax
    return fig, _replace_axes(ax, fig, kind)


#: Default options of the maps; change them once for a session, e.g.
#: ``pypisces.plotting.MAP_DEFAULTS.update(land="mask", coastlines=False)``.
#:
#: * ``background``: colour of the map where there is no value and no land,
#:   i.e. the "no data" areas (``"white"``), distinct from the land.
#: * ``land``: ``"auto"`` (default) Natural Earth land if its shapefile is on
#:   disk (see :mod:`pypisces.naturalearth`), else the land mask given to
#:   :func:`plot_map` (``land_mask=``, e.g. the ORCA grid), else, with a
#:   warning, every cell without value is drawn as land (land and "no data"
#:   then look the same); ``True`` Natural Earth land, downloaded by cartopy
#:   if needed; ``"mask"`` only the ``land_mask`` (or, without one, every
#:   cell without value); ``False`` nothing.
#: * ``coastlines``: ``False`` (default: no coastline line, the land fill marks
#:   the coast); ``"auto"`` Natural Earth coastlines if on disk; ``True``
#:   always (cartopy downloads them if needed).
#: * ``land_color``: grey of the land (``"0.6"``).
#: * ``land_mask``: default ``land_mask`` of :func:`plot_map`, e.g.
#:   ``MAP_DEFAULTS["land_mask"] = grid`` once: every native ORCA field is then
#:   drawn with the model land in grey (fields of other shapes ignore it).
#: * ``scale``: Natural Earth resolution, ``"auto"`` (by map extent among the
#:   ones on disk) or ``"110m"``, ``"50m"``, ``"10m"``.
#:
#: Download the shapefiles once with ``pp.download_natural_earth()``.
MAP_DEFAULTS = {"coastlines": False, "land": "auto", "land_color": "0.6", "background": "white", "scale": "auto",
                "seam": "fast"}
_WARNED_NO_LAND = []


def add_land_and_coastlines(ax, land=None, coastlines=None, extent_deg=None, land_color=None, scale=None,
                            coast_kwargs=None, land_mask_drawn=False, background=None, land_zorder=1,
                            below_surface=False):
    """Land and coastlines of a map, following :data:`MAP_DEFAULTS` (see
    there). The axes background (cells without value that are not land:
    "no data") is ``background`` (white by default); the land is drawn in
    ``land_color`` from Natural Earth when wanted and available.
    ``land_mask_drawn``: the caller already drew the land from a mask. When
    there is neither, the cells without value are shown in the land colour
    (as before), with a warning. Returns ``(land_scale, coast_scale)`` (None
    when not drawn from Natural Earth). ``below_surface``: the field is below
    the sea surface; its missing cells include the shelf, which must not be
    painted as land, so the fallback above is not used."""
    from . import naturalearth as ne
    land = MAP_DEFAULTS["land"] if land is None else land
    coastlines = MAP_DEFAULTS["coastlines"] if coastlines is None else coastlines
    color = MAP_DEFAULTS["land_color"] if land_color is None else land_color
    scale = MAP_DEFAULTS.get("scale", "auto") if scale is None else scale
    background = MAP_DEFAULTS.get("background", "white") if background is None else background
    ckw = dict(linewidth=0.8)
    ckw.update(coast_kwargs or {})
    ax.set_facecolor(background)              # "no data" cells
    land_scale = coast_scale = None
    if land is True:
        land_scale = ne.add_land(ax, color, scale, extent_deg=extent_deg, zorder=land_zorder)
        if land_scale is None:                # not on disk: let cartopy download it
            ax.add_feature(cfeature.LAND, facecolor=color, zorder=land_zorder)
            land_scale = "110m"
    elif land == "auto":
        land_scale = ne.add_land(ax, color, scale, extent_deg=extent_deg, zorder=land_zorder)
    if land is not False and land_scale is None and not land_mask_drawn and below_surface:
        if not _WARNED_NO_LAND:
            _WARNED_NO_LAND.append(True)
            import warnings
            warnings.warn("plot_map: no land to draw (no Natural Earth on disk and no grid of the field's shape): "
                          "run pp.download_natural_earth() once, or pass land_mask=grid.", stacklevel=3)
    if land is not False and land_scale is None and not land_mask_drawn and not below_surface:
        ax.set_facecolor(color)               # no land source: cells without values drawn as land
        if not _WARNED_NO_LAND:
            _WARNED_NO_LAND.append(True)
            import warnings
            warnings.warn("plot_map: no Natural Earth land on disk and no land_mask: cells without value are drawn "
                          "in the land colour (land and 'no data' look the same). Run pp.download_natural_earth() "
                          "once, or pass land_mask=grid.", stacklevel=3)
    if coastlines is True:
        coast_scale = ne.add_coastlines(ax, scale=scale, extent_deg=extent_deg, **ckw)
        if coast_scale is None:
            ax.coastlines(zorder=2, **ckw)
            coast_scale = "auto"
    elif coastlines == "auto":
        coast_scale = ne.add_coastlines(ax, scale=scale, extent_deg=extent_deg, **ckw)
    return land_scale, coast_scale


def _extent_deg(extent=None, lat_limit=None):
    """Rough size (degrees) of a map, to choose the Natural Earth scale."""
    if extent is not None:
        return max(abs(extent[1] - extent[0]), abs(extent[3] - extent[2]))
    if lat_limit is not None:
        return 2 * (90 - abs(lat_limit))
    return None


def _label(da, label=None):
    if label is not None:
        return label
    name = da.attrs.get("long_name", da.attrs.get("standard_name", da.name or ""))
    units = da.attrs.get("units")
    return f"{name} [{units}]" if units else str(name)


def _norm(cmap, levels, vmin, vmax, extend):
    cmap = plt.get_cmap(cmap)
    if levels is None:
        return cmap, None
    levels = np.asarray(levels) if np.ndim(levels) else np.linspace(vmin, vmax, int(levels) + 1)
    return cmap, mcolors.BoundaryNorm(levels, cmap.N, extend=extend)


def _robust_limits(data, vmin, vmax, robust):
    if robust and (vmin is None or vmax is None):
        v = np.asarray(data)[np.isfinite(data)]
        if v.size:
            vmin = np.percentile(v, 2) if vmin is None else vmin
            vmax = np.percentile(v, 98) if vmax is None else vmax
    return vmin, vmax


def _time_axis(t):
    """Matplotlib-friendly time values (handles cftime calendars)."""
    vals = np.asarray(t)
    if np.issubdtype(vals.dtype, np.datetime64):
        return vals
    try:
        import warnings
        with warnings.catch_warnings():  # only used for the axis: calendar shift is harmless
            warnings.simplefilter("ignore", RuntimeWarning)
            return xr.CFTimeIndex(vals).to_datetimeindex(time_unit="ns")
    except Exception:  # decimal years as a last resort
        return np.array([v.year + (v.dayofyr - 0.5) / v.daysinyear for v in vals])


def _format_time_axis(ax, values):
    """Concise date labels (readable in small subplots)."""
    import matplotlib.dates as mdates
    if np.issubdtype(np.asarray(values).dtype, np.datetime64):
        loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


# --------------------------------------------------------------------- maps
def _polar_setup(polar, lat_limit, central_longitude):
    """Projection, extent and data latitude limit for ``polar="north"/"south"``."""
    if polar == "north":
        lat_limit = 50.0 if lat_limit is None else lat_limit
        return ccrs.NorthPolarStereo(central_longitude=central_longitude), [-180, 180, lat_limit, 90], lat_limit
    if polar == "south":
        lat_limit = -50.0 if lat_limit is None else lat_limit
        return ccrs.SouthPolarStereo(central_longitude=central_longitude), [-180, 180, -90, lat_limit], lat_limit
    raise ValueError("polar must be 'north' or 'south'")


def _circular_boundary(ax):
    import matplotlib.path as mpath
    t = np.linspace(0, 2 * np.pi, 200)
    circle = mpath.Path(np.vstack([np.sin(t), np.cos(t)]).T * 0.5 + 0.5)
    ax.set_boundary(circle, transform=ax.transAxes)


_AZIMUTHAL = ("NorthPolarStereo", "SouthPolarStereo", "Stereographic", "Orthographic", "LambertAzimuthalEqualArea",
              "AzimuthalEquidistant", "NearsidePerspective", "Gnomonic")


def _far_cells(lon, lat, factor=10.0, dilate=True):
    """Cells with a neighbour (along x or y) more than ``factor`` times the
    median grid step away on the sphere, or with no coordinates: wrong
    positions in the file (e.g. lon = lat = 0 left by land-processor
    elimination). Drawing them would stretch cells across the map."""
    from .grid import lonlat_to_xyz
    P = lonlat_to_xyz(lon, lat)
    out = ~np.isfinite(P).all(axis=-1)
    for axis in (0, 1):
        far = np.linalg.norm(np.diff(P, axis=axis), axis=-1)
        step = np.nanmedian(far)
        d = ~np.isfinite(far) | (far > factor * step)
        lo = [slice(None)] * 2
        hi = [slice(None)] * 2
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        out[tuple(lo)] |= d
        out[tuple(hi)] |= d
    if dilate and out.any():
        from scipy.ndimage import binary_dilation
        out = binary_dilation(out, structure=np.ones((3, 3), bool))
    return out


def plot_map(da, ax=None, fig=None, projection=None, central_longitude=0.0, cmap="viridis", vmin=None, vmax=None,
             levels=None, extend="both", robust=True, coastlines=None, land=None, gridlines=True,
             extent=None, colorbar=True, cbar_label=None, title=None, figsize=(10, 5), polar=None, lat_limit=None,
             circular=None, land_mask=None, background=None, seam=None, scale=None, grid=None, point=None,
             **kwargs):
    """Map of a 2-D field on the native ORCA grid (2-D lon/lat) or on a
    regular grid (1-D lon/lat).

    ``point`` ("T", "U", "V" or "F") with ``grid``: draw the field at the
    positions of that point type of the C-grid (``glamu``/``gphiu``...), masked
    with its own mask (``umask``, ``vmask``). Default: the ``grid_point``
    attribute set by :func:`open_nemo` (U and V files are detected), else T.
    Fields read with ``open_nemo(..., grid=grid)`` already carry the U/V
    positions, so ``grid`` is only needed for raw arrays.

    Cells without value that are not land ("no data": sea ice, polar night,
    regions an atlas does not cover...) are drawn in ``background`` (default
    white, :data:`MAP_DEFAULTS`), the land in grey (``land_color``), so the
    two cannot be confused. ``land_mask``: True on land, as an array of the
    shape of ``da``, a DataArray, or an :class:`~pypisces.ORCAGrid` (its
    land, for native ORCA fields); used when Natural Earth is not on disk or
    with ``land="mask"``.

    ``land`` (default :data:`MAP_DEFAULTS`: ``"auto"``): only the Natural
    Earth land at its crudest resolution (110m, or ``scale=``) when its
    shapefile is on disk (``pp.download_natural_earth()``); otherwise the
    model land, in grey (``land_color``, "0.6"), without any download.
    ``"natural"``: Natural Earth only, resolution chosen from the map extent
    (or ``scale=``). ``True`` forces Natural Earth (cartopy
    downloads it if needed), ``"mask"`` uses only the model land, ``False``
    draws nothing. ``coastlines`` (default False): no coastline line;
    ``"auto"`` / ``True`` draw the Natural Earth coastlines.

    ``polar="north"`` / ``"south"``: polar stereographic map poleward of
    ``lat_limit`` (default ±50°) with a round boundary. On azimuthal
    projections the cells are drawn in projected coordinates, which are
    continuous across the pole and the ORCA north fold (no wrapping
    artefacts).

    ``pcolormesh`` is used so each model cell is drawn with its true
    footprint. ``seam`` (default :data:`MAP_DEFAULTS` ``"fast"``): the cells
    are drawn in projected coordinates and the one or two cells along the
    map edge (the seam, e.g. the dateline on a map centred on 0°) are left
    blank, which is several times faster; ``"exact"`` lets cartopy split
    those cells at the edge (slow: every such cell is reprojected as a
    polygon, ~1.5 s per ORCA1 map).

    Land: by default the model land cells (``land_mask``, e.g. the grid) are
    drawn in grey over Natural Earth, at the model resolution. ``land="natural"``
    draws only the Natural Earth land, on top of the data, with its precise
    coastline (model land cells under real sea, e.g. a lake or bay closed in
    the model, then show as white "no data"); ``land_mask=False`` uses
    Natural Earth too, under the data; ``scale`` = "110m", "50m" or "10m" its resolution
    (default "auto" from the map extent; "10m" needs
    ``pp.download_natural_earth(scales=("110m", "50m", "10m"))``).
    """
    seam = MAP_DEFAULTS.get("seam", "fast") if seam is None else seam
    if ccrs is None:
        raise ImportError("plot_map requires cartopy")
    da = da.squeeze()
    if da.ndim != 2:
        raise ValueError(f"plot_map needs a 2-D field, got dims {da.dims}")
    if grid is not None or point is not None:
        da = _on_point(da, grid, point)
        if land_mask is None and grid is not None:
            land_mask = grid
    if polar is not None:
        proj_p, extent_p, lat_limit = _polar_setup(polar, lat_limit, central_longitude)
        projection = projection or proj_p
        extent = extent or extent_p
        circular = True if circular is None else circular
    if projection is None:
        current = getattr(ax, "projection", None)
        projection = current if isinstance(current, ccrs.Projection) else ccrs.Robinson(central_longitude=central_longitude)
    fig, ax = get_fig_ax(ax, fig, figsize, projection=projection)
    if polar is not None and type(ax.projection).__name__ != type(projection).__name__:
        ax = _replace_axes(ax, fig, projection)          # an existing non-polar map is turned polar
    lon, lat = da["lon"].values, da["lat"].values
    values = da.values
    if lon.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
        if da.dims[0] in ("lon", "longitude", "x"):    # (lon, lat) field
            lon, lat = lon.T, lat.T
    lon0, lat0 = lon, lat                              # before polar cropping / seam column
    azimuthal = type(ax.projection).__name__ in _AZIMUTHAL
    if polar is not None:  # keep only the rows that reach the plotted cap (+ margin)
        cap = (lat >= lat_limit - 10) if polar == "north" else (lat <= lat_limit + 10)
        rows = np.flatnonzero(cap.any(axis=1))
        lon, lat, values = lon[rows], lat[rows], values[rows]
        values = np.where(cap[rows], values, np.nan)
    data = np.ma.masked_invalid(values)
    drop = None                                  # cells not drawn (seam), also left out of the land layer
    if azimuthal:  # draw in projected coordinates: continuous across the pole / north fold
        # close the periodic seam (last column -> first column) when the grid is global in x
        from .grid import lonlat_to_xyz
        p0, p1, p2 = (lonlat_to_xyz(lon[:, k], lat[:, k]) for k in (0, -1, 1))
        gap = np.nanmedian(np.linalg.norm(p0 - p1, axis=-1))
        step = np.nanmedian(np.linalg.norm(p0 - p2, axis=-1))
        if np.isfinite(gap) and gap < 2.5 * step:
            lon = np.concatenate([lon, lon[:, :1]], axis=1)
            lat = np.concatenate([lat, lat[:, :1]], axis=1)
            data = np.ma.concatenate([data, data[:, :1]], axis=1)
            values = np.concatenate([values, values[:, :1]], axis=1)
        xyz = ax.projection.transform_points(ccrs.PlateCarree(), lon, lat)
        X, Y = xyz[..., 0], xyz[..., 1]
        bad = ~np.isfinite(X) | ~np.isfinite(Y)
        X, Y = np.where(bad, 0.0, X), np.where(bad, 0.0, Y)
        data = np.ma.masked_where(bad | np.ma.getmaskarray(data), data)
        transform = ax.projection
    elif seam == "exact":  # unwrap longitudes along rows, cartopy splits the cells crossing the map edge (slow)
        X, Y = np.rad2deg(np.unwrap(np.deg2rad(lon), axis=-1)), lat
        drop = _far_cells(lon, lat)
        data = np.ma.masked_where(drop | np.ma.getmaskarray(data), data)
        transform = ccrs.PlateCarree()
    else:  # fast: projected coordinates, the cells touching the map edge (seam) are left out
        xyz = ax.projection.transform_points(ccrs.PlateCarree(), lon, lat)
        X, Y = xyz[..., 0], xyz[..., 1]
        bad = ~np.isfinite(X) | ~np.isfinite(Y)
        X, Y = np.where(bad, 0.0, X), np.where(bad, 0.0, Y)
        width = float(np.diff(ax.projection.x_limits)[0])
        jump = np.zeros(X.shape, bool)
        jump |= _far_cells(lon, lat, dilate=False)                    # wrong coordinates (cells far apart)
        for axis in (0, 1):
            d = np.abs(np.diff(X, axis=axis)) > 0.25 * width          # neighbours on opposite sides of the seam
            lo = [slice(None)] * 2
            hi = [slice(None)] * 2
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            jump[tuple(lo)] |= d
            jump[tuple(hi)] |= d
        # shading="auto" puts the cell corners half-way between neighbouring centres, so the
        # cells next to a seam pair also get a corner in the middle of the map: drop them too
        from scipy.ndimage import binary_dilation
        drop = binary_dilation(bad | jump, structure=np.ones((3, 3), bool))
        data = np.ma.masked_where(drop | np.ma.getmaskarray(data), data)
        transform = None          # already projected: plain matplotlib, no cartopy wrapping
    def _mesh(*a, transform=None, **k):
        import warnings
        with warnings.catch_warnings():     # curvilinear coordinates are never monotonic: expected
            warnings.filterwarnings("ignore", message=".*not monotonically increasing or decreasing.*")
            if transform is None:     # bypass GeoAxes.pcolormesh (its seam test reprojects cells as polygons)
                import matplotlib.axes as maxes
                return maxes.Axes.pcolormesh(ax, *a, **k)
            return ax.pcolormesh(*a, transform=transform, **k)
    vmin, vmax = _robust_limits(values, vmin, vmax, robust)
    cmap, norm = _norm(cmap, levels, vmin, vmax, extend)
    kw = dict(transform=transform, cmap=cmap, shading="auto", rasterized=True)
    kw.update(dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax))
    kw.update(kwargs)
    pm = _mesh(X, Y, data, **kw)
    land_opt = MAP_DEFAULTS["land"] if land is None else land
    drawn = False
    if land_mask is None:
        land_mask = MAP_DEFAULTS.get("land_mask")
    if land_mask is None:                       # no mask given: a grid of this session with the field's shape
        from .grid import known_grids
        grids = known_grids()
        same = [g for g in grids if g.mask2d.shape == da.shape]
        land_mask = same[0] if same else (grids[0] if grids and np.ndim(da["lon"]) == 1 else None)
    if land_opt == "auto":                      # Natural Earth only, crude (110m); the model land if it is missing
        from . import naturalearth as ne
        if scale is None and MAP_DEFAULTS.get("scale", "auto") == "auto":
            have = ne.natural_earth_available("land")             # the crudest scale on disk (110m first)
            scale = next((s_ for s_ in ("110m", "50m", "10m") if s_ in have), "110m")
        if ne.choose_scale("land", None, scale or MAP_DEFAULTS.get("scale", "auto")) is not None:
            land_mask = False
    if land_mask is not None and land_mask is not False and land_opt is not False and land_opt != "natural":
        if True:
            lm = _land_mask_values(land_mask, da, lon0, lat0)
            if lm is not None:
                if polar is not None:
                    lm = lm[rows]
                if azimuthal and lm.shape[1] + 1 == X.shape[1]:
                    lm = np.concatenate([lm, lm[:, :1]], axis=1)
                if lm.shape == np.shape(X):
                    color = MAP_DEFAULTS["land_color"]
                    show = lm & np.ma.getmaskarray(data) & (True if drop is None else ~drop)
                    _mesh(X, Y, np.ma.masked_where(~show, np.ones(lm.shape)),
                                  transform=transform, cmap=mcolors.ListedColormap([color]), shading="auto",
                                  rasterized=True, zorder=pm.get_zorder() + 0.1)
                    drawn = True
    add_land_and_coastlines(ax, "auto" if land_opt == "natural" else land, coastlines,
                            extent_deg=_extent_deg(extent, lat_limit if polar else None), scale=scale,
                            land_mask_drawn=drawn, background=background,
                            land_zorder=pm.get_zorder() + 0.2,          # land always over the ocean data
                            below_surface=_below_surface(da))
    if gridlines:
        gkw = dict(xlocs=np.arange(-180, 180, 30 if polar else 60)) if (polar or azimuthal) else {}
        ax.gridlines(linewidth=0.5, color="0.5", alpha=0.6, draw_labels=False, **gkw)
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    else:
        ax.set_global()
    if circular:
        _circular_boundary(ax)
    if colorbar:
        fig.colorbar(pm, ax=ax, orientation="vertical" if polar else "horizontal", shrink=0.6 if not polar else 0.8,
                     pad=0.05, extend=extend, label=_label(da, cbar_label))
    ax.set_title(title if title is not None else (da.name or ""))
    return fig, ax, pm


_LAND_ON_GRID = {}


def _below_surface(da):
    """True when the 2-D field is a level below the surface (scalar depth > 1 m)."""
    for name in ("depth", "deptht", "z", "lev"):
        if name in da.coords and da[name].size == 1:
            try:
                return float(da[name]) > 1.0
            except (TypeError, ValueError):
                return False
    return False


def _on_point(da, grid, point=None):
    """``da`` with the lon/lat and mask of its C-grid point type (T, U, V, F)."""
    point = (point or da.attrs.get("grid_point", "T")).upper()
    if point not in ("T", "U", "V", "F"):
        raise ValueError(f"point must be T, U, V or F, got {point!r}")
    if grid is not None:
        if da.dims != ("y", "x"):
            da = da.rename(dict(zip(da.dims, ("y", "x"))))
        lo, la = grid.lonlat(point)
        drop = [c for c in ("lon", "lat", "nav_lon", "nav_lat") if c in da.coords]
        da = da.drop_vars(drop).assign_coords(lon=(("y", "x"), np.asarray(lo)), lat=(("y", "x"), np.asarray(la)))
        if point in ("T", "U", "V"):
            da = grid.wet(da, point)
    return da.assign_attrs(grid_point=point)


def _land_mask_values(land_mask, da, lon=None, lat=None):
    """Boolean land array matching the 2-D field ``da`` (None if it cannot
    be matched). The land is always the land at the surface (sea level), not
    at the depth of the field: shelf cells shallower than that depth are not
    land. With an :class:`~pypisces.ORCAGrid` and a field on another grid
    (e.g. a regular 1° grid), each point takes the surface land/sea of the
    nearest model cell."""
    m = land_mask
    if hasattr(m, "mask2d"):                       # ORCAGrid: surface land (of the field's point type)
        pt = str(da.attrs.get("grid_point", "T")).upper()
        land = ~(m.point_mask(pt, surface=True).values.astype(bool) if pt in ("U", "V") else
                 m.mask2d.values.astype(bool))
        if land.shape == da.shape:
            return land
        if lon is None or lat is None or np.shape(lon) != da.shape:
            return None
        key = (id(m), np.shape(lon), float(np.nanmean(lon)), float(np.nanmean(lat)))
        if key not in _LAND_ON_GRID:
            from scipy.spatial import cKDTree
            from .grid import lonlat_to_xyz
            src = lonlat_to_xyz(m.lon.values.ravel(), m.lat.values.ravel())
            ok = np.isfinite(src).all(axis=1)
            tree = cKDTree(src[ok])
            dist, idx = tree.query(lonlat_to_xyz(np.ravel(lon), np.ravel(lat)))
            step = np.deg2rad(float(getattr(m, "nominal_resolution_km", 100.0)) / 111.0)
            out = land.ravel()[ok][idx] & (dist < 3 * max(step, 1e-3))
            if len(_LAND_ON_GRID) > 8:
                _LAND_ON_GRID.clear()
            _LAND_ON_GRID[key] = out.reshape(np.shape(lon))
        return _LAND_ON_GRID[key]
    vals = np.asarray(getattr(m, "values", m)).astype(bool)
    if "depth" in getattr(m, "dims", ()):          # a 3-D mask: take the surface
        vals = np.asarray(m.isel(depth=0).values).astype(bool)
    vals = np.squeeze(vals)
    return vals if vals.shape == da.shape else None


# ---------------------------------------------------- depth vs x diagrams
def plot_depth_section(da, x=None, ax=None, fig=None, cmap="viridis", vmin=None, vmax=None, levels=None,
                       extend="both", robust=True, contours=None, depth_max=None, kind="pcolormesh",
                       colorbar=True, cbar_label=None, title=None, xlabel=None, figsize=(10, 4.5),
                       land_color="0.6", **kwargs):
    """Generic depth-vs-X diagram: transect (X = distance/lon/lat), zonal or
    meridional mean (X = lat or lon) or Hovmoller (X = time).

    ``contours`` : list of values for black contour lines on top.
    Missing values (bathymetry) are drawn in ``land_color``.
    """
    da = da.squeeze()
    if x is None:
        x = [d for d in da.dims if d != "depth"][0]
    da = da.transpose("depth", ...)
    if x == "time" and da["time"].ndim == 1:      # repeated or unsorted times would break the cell edges
        idx = da.indexes.get("time")
        if idx is not None and idx.has_duplicates:
            da = da.groupby("time").mean()
        elif idx is not None and not idx.is_monotonic_increasing:
            da = da.sortby("time")
    fig, ax = get_fig_ax(ax, fig, figsize)
    xv = da[x].values
    if x == "time":
        xv = _time_axis(xv)
    elif x == "lon" and np.ndim(xv) == 1:
        xv = np.rad2deg(np.unwrap(np.deg2rad(xv)))
    z = da["depth"].values
    data = np.ma.masked_invalid(da.values)
    vmin, vmax = _robust_limits(da.values, vmin, vmax, robust)
    cmap, norm = _norm(cmap, levels, vmin, vmax, extend)
    kw = dict(cmap=cmap)
    kw.update(dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax))
    kw.update(kwargs)
    if kind == "contourf":
        from matplotlib.ticker import MaxNLocator
        lev = norm.boundaries if norm is not None else MaxNLocator(20).tick_values(vmin, vmax)
        kw.pop("norm", None); kw.pop("vmin", None); kw.pop("vmax", None)
        pm = ax.contourf(xv, z, data, levels=lev, extend=extend, **kw)
    else:
        pm = ax.pcolormesh(xv, z, data, shading="auto", rasterized=True, **kw)
    ax.grid(False)                                   # filled field: no grid across the colours
    if contours is not None:
        cs = ax.contour(xv, z, data, levels=contours, colors="k", linewidths=0.9)
        ax.clabel(cs, fontsize="x-small", fmt="%g")
    ax.set_facecolor(land_color)
    if x == "time":
        _format_time_axis(ax, xv)
    ax.set_ylim(depth_max if depth_max is not None else np.nanmax(z), 0)
    ax.set_ylabel("Depth [m]")
    ax.set_xlabel(xlabel or {"lat": "Latitude [°N]", "lon": "Longitude [°E]", "distance": "Distance [km]",
                             "time": "Time"}.get(x, x))
    if colorbar:
        fig.colorbar(pm, ax=ax, extend=extend, label=_label(da, cbar_label))
    ax.set_title(title if title is not None else (da.name or ""))
    return fig, ax, pm


def plot_section(sec, x="distance", **kwargs):
    """Plot a transect from :func:`pypisces.sections.section`. ``x`` can be
    "distance", "lon" or "lat" (the along-track coordinates)."""
    if x != "distance":
        sec = sec.swap_dims(distance=x)
    return plot_depth_section(sec, x=x, **kwargs)


def _crop_to_data(da, x, margin=0.03):
    """Coordinate ``x`` restricted to the span of the columns holding data
    (e.g. a meridional mean over a region has values only at its longitudes)."""
    has = da.notnull()
    for d in [d for d in has.dims if d != x]:
        has = has.any(d)
    xs = da[x].values[np.asarray(has)]
    if xs.size == 0:
        return da
    lo, hi = float(np.min(xs)), float(np.max(xs))
    pad = margin * (hi - lo) if hi > lo else 1.0
    return da.where((da[x] >= lo - pad) & (da[x] <= hi + pad), drop=True)


def plot_zonal_mean(zm, crop=True, **kwargs):
    """Latitude-depth diagram of a zonal mean (from ``zonal_mean``). With
    ``crop`` (default), the latitude axis covers only the latitudes with
    data (e.g. a mean over a region)."""
    return plot_depth_section(_crop_to_data(zm, "lat") if crop else zm, x="lat", **kwargs)


def plot_meridional_mean(mm, crop=True, **kwargs):
    """Longitude-depth diagram of a meridional mean (from ``meridional_mean``).
    With ``crop`` (default), the longitude axis covers only the longitudes
    with data, e.g. 120-290°E for a mean over the equatorial Pacific
    (``crop=False`` shows the whole ``lon0`` .. ``lon0`` + 360 axis)."""
    return plot_depth_section(_crop_to_data(mm, "lon") if crop else mm, x="lon", **kwargs)


def plot_hovmoller(da, y="depth", **kwargs):
    """Hovmoller diagram: time on X, depth (or latitude) on Y, variable as
    colours. For ``y="lat"`` the latitude axis is not inverted."""
    if y == "depth":
        return plot_depth_section(da, x="time", **kwargs)
    da = da.squeeze().transpose(y, "time")
    fig, ax = get_fig_ax(kwargs.pop("ax", None), kwargs.pop("fig", None), kwargs.pop("figsize", (10, 4.5)))
    vmin, vmax = _robust_limits(da.values, kwargs.pop("vmin", None), kwargs.pop("vmax", None),
                                kwargs.pop("robust", True))
    cbar_label, title = kwargs.pop("cbar_label", None), kwargs.pop("title", None)
    tv = _time_axis(da["time"].values)
    pm = ax.pcolormesh(tv, da[y].values, np.ma.masked_invalid(da.values), shading="auto", vmin=vmin, vmax=vmax,
                       **kwargs)
    ax.grid(False)
    _format_time_axis(ax, tv)
    fig.colorbar(pm, ax=ax, label=_label(da, cbar_label))
    ax.set_ylabel({"lat": "Latitude [°N]", "lon": "Longitude [°E]"}.get(y, y))
    ax.set_title(title if title is not None else (da.name or ""))
    return fig, ax, pm


# --------------------------------------------------------------- profiles
def plot_profile(profiles, labels=None, ax=None, fig=None, depth_max=None, xlabel=None, title=None,
                 figsize=(4.5, 6), styles=None, envelopes=None, alpha=0.25, **kwargs):
    """Vertical profile(s): variable on X, depth (downward) on Y.

    ``profiles`` : a DataArray with a ``depth`` dim, or a list of them (e.g.
    model and WOA on different depth levels).
    ``envelopes`` : list (one per profile, or None) of ``(low, high)``
    profiles shaded around each line, e.g. the ``q10``/``q90`` or
    ``mean -/+ std`` from ``horizontal_stat`` / ``RegionMask.stat``.
    """
    if isinstance(profiles, xr.DataArray):
        profiles = [profiles]
    profiles = list(compute_once(list(profiles)))
    labels = labels or [None] * len(profiles)
    styles = styles or [{}] * len(profiles)
    envelopes = envelopes or [None] * len(profiles)
    fig, ax = get_fig_ax(ax, fig, figsize)
    for p, lab, st, env in zip(profiles, labels, styles, envelopes):
        p = p.squeeze()
        (line,) = ax.plot(p.values, p["depth"].values, label=lab, **{**kwargs, **st})
        if env is not None:
            lo, hi = (e.squeeze() for e in env)
            ax.fill_betweenx(lo["depth"].values, lo.values, hi.values, color=line.get_color(), alpha=alpha,
                             linewidth=0)
    ax.set_ylim(depth_max if depth_max is not None else max(float(p["depth"].max()) for p in profiles), 0)
    ax.set_ylabel("Depth [m]")
    ax.set_xlabel(xlabel or _label(profiles[0]))
    ax.grid(alpha=0.3)
    if any(labels):
        ax.legend()
    if title:
        ax.set_title(title)
    return fig, ax


def plot_timeseries(series, labels=None, ax=None, fig=None, ylabel=None, title=None, figsize=(9, 3.5), **kwargs):
    """Time series (one DataArray or a list)."""
    if isinstance(series, xr.DataArray):
        series = [series]
    series = list(compute_once(list(series)))
    labels = labels or [None] * len(series)
    fig, ax = get_fig_ax(ax, fig, figsize)
    for s, lab in zip(series, labels):
        tv = _time_axis(s["time"].values)
        ax.plot(tv, s.values, label=lab, **kwargs)
    _format_time_axis(ax, tv)
    ax.set_ylabel(ylabel or _label(series[0]))
    ax.grid(alpha=0.3)
    if any(labels):
        ax.legend()
    if title:
        ax.set_title(title)
    return fig, ax


# ------------------------------------------------------ model vs observations
def compute_once(*objs):
    """Compute every lazy (dask) xarray object among ``objs`` (or in lists of
    them) in **one** pass, so that inputs sharing files are read once and a
    lazy field used several times by a plot is not recomputed each time.
    Non-lazy objects and None are returned unchanged, with the same nesting."""
    import dask

    def lazy(o):
        return isinstance(o, (xr.DataArray, xr.Dataset)) and (
            any(hasattr(v.data, "dask") for v in o.variables.values()) if isinstance(o, xr.Dataset)
            else hasattr(o.data, "dask"))
    flat, where = [], []
    for i, o in enumerate(objs):
        if isinstance(o, (list, tuple)):
            for j, x in enumerate(o):
                if lazy(x):
                    flat.append(x)
                    where.append((i, j))
        elif lazy(o):
            flat.append(o)
            where.append((i, None))
    if not flat:
        return objs if len(objs) > 1 else objs[0]
    done = dask.compute(*flat)
    out = [list(o) if isinstance(o, (list, tuple)) else o for o in objs]
    for (i, j), x in zip(where, done):
        if j is None:
            out[i] = x
        else:
            out[i][j] = x
    return tuple(out) if len(out) > 1 else out[0]


def plot_comparison(model, obs, cmap="viridis", bias_cmap="RdBu_r", vmin=None, vmax=None, bias_max=None,
                    titles=("Model", "Observations", "Model - Obs"), cbar_label=None, projection=None,
                    figsize=(16, 4.2), axes=None, fig=None):
    """Three maps (model, obs, bias) on a common regular grid; for 2-D
    lat-depth fields (e.g. zonal means) depth sections are drawn instead.

    ``axes``: three existing axes (e.g. one row of a larger ``plt.subplots``
    grid; plain axes are turned into maps when needed). Default: a new
    1 x 3 figure (or three panels of ``fig``).
    """
    model, obs = compute_once(model, obs)
    bias = model - obs
    if vmin is None or vmax is None:
        both = np.concatenate([np.ravel(model.values), np.ravel(obs.values)])
        vmin, vmax = _robust_limits(both, vmin, vmax, True)
    if bias_max is None:
        b = np.abs(bias.values[np.isfinite(bias.values)])
        bias_max = np.percentile(b, 98) if b.size else 1.0
    is_map = "depth" not in model.squeeze().dims
    if is_map:
        projection = projection or ccrs.Robinson()
        f = plot_map
    else:
        projection = None
        f = plot_depth_section
    if axes is None:
        fig = fig or plt.figure(figsize=figsize, constrained_layout=not is_map)
        axes = [fig.add_subplot(1, 3, k + 1, projection=projection) for k in range(3)]
    else:
        axes = list(np.ravel(axes))
        fig = fig or axes[0].figure
        axes = [get_fig_ax(a, fig, projection=projection)[1] for a in axes]
    lab = _label(obs if cbar_label is None else model, cbar_label)
    f(model, ax=axes[0], cmap=cmap, vmin=vmin, vmax=vmax, title=titles[0], cbar_label=lab, robust=False)
    f(obs, ax=axes[1], cmap=cmap, vmin=vmin, vmax=vmax, title=titles[1], cbar_label=lab, robust=False)
    f(bias, ax=axes[2], cmap=bias_cmap, vmin=-bias_max, vmax=bias_max, title=titles[2], cbar_label=lab,
      robust=False)
    return fig, axes


# ------------------------------------------------------------------ regions
def plot_regions(rmask, ax=None, fig=None, labels=True, cmap="tab20", fontsize="x-small", colorbar=None, title=None,
                 ocean_color="#e6f0f7", **kwargs):
    """Categorical map of a :class:`pypisces.regions.RegionMask`.

    With ``labels`` each region name (or its code, when a colour bar lists
    the names) is written at its most central cell; a colour bar with the
    names is added when there are <= 30 regions. Ocean cells outside every
    region are drawn in ``ocean_color`` (land stays grey). Any
    :func:`plot_map` option applies, e.g. ``polar="north", lat_limit=55``.
    """
    from .grid import lonlat_to_xyz

    codes = rmask.codes
    n = max(rmask.names) if rmask.names else 1
    base = plt.get_cmap(cmap)
    pool = list(base.colors) if hasattr(base, "colors") else [base(k / max(n - 1, 1)) for k in range(n)]
    if n > len(pool) - 2 and cmap == "tab20":
        pool += list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)

    def _greyish(c):
        r, g, b = mcolors.to_rgb(c)
        return max(r, g, b) - min(r, g, b) < 0.08          # would look like land

    pool = [c for c in pool if not _greyish(c)]
    colors = [pool[k % len(pool)] for k in range(n)]
    ocean = getattr(rmask, "ocean", None)
    if ocean is not None and ocean_color:
        cm = mcolors.ListedColormap([ocean_color] + colors)
        da = codes.where(ocean | (codes > 0)).astype(float).rename(rmask.name)
        levels = np.arange(-0.5, n + 1)
    else:
        cm = mcolors.ListedColormap(colors)
        da = codes.where(codes > 0).astype(float).rename(rmask.name)
        levels = np.arange(0.5, n + 1)
    fig, ax, pm = plot_map(da, ax=ax, fig=fig, cmap=cm, levels=levels, extend="neither", robust=False,
                           colorbar=False, title=title if title is not None else rmask.name, **kwargs)
    if colorbar is None:
        colorbar = len(rmask.names) <= 30
    if colorbar:
        cb = fig.colorbar(pm, ax=ax, orientation="vertical", shrink=0.8, pad=0.02,
                          ticks=list(rmask.names), boundaries=np.arange(0.5, n + 1), values=np.arange(1, n + 1))
        cb.ax.set_yticklabels([f"{c}. {nm}" for c, nm in rmask.names.items()], fontsize=fontsize)
    if labels:
        lon2, lat2 = codes["lon"].values, codes["lat"].values
        if lon2.ndim == 1:
            lon2, lat2 = np.meshgrid(lon2, lat2)
        xyz = lonlat_to_xyz(lon2, lat2)
        c = codes.values
        for code, name in rmask.names.items():
            sel = c == code
            if not sel.any():
                continue
            pts = xyz[sel]
            centre = pts.mean(0)
            k = np.argmax(pts @ centre)  # cell closest to the region's centre of mass
            ax.text(lon2[sel][k], lat2[sel][k], name if not colorbar else str(code),
                    transform=ccrs.PlateCarree(), fontsize=fontsize, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    return fig, ax, pm
