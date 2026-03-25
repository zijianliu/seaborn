# flake8: noqa
"""
Violin plot specific utilities.

This module contains functionality specific to violin plots, including
KDE computation, normalization, and inner plot elements.
"""
import warnings
import numpy as np
import matplotlib as mpl
from matplotlib.collections import PathCollection

from seaborn._stats.density import KDE
from seaborn.utils import _get_transform_functions


class ViolinData:
    """Container for violin plot data and metadata."""

    __slots__ = [
        "position", "observations", "density", "support",
        "kwargs", "sub_vars", "ax", "group_key"
    ]

    def __init__(
        self, position, observations, density, support,
        kwargs, sub_vars, ax, group_key=None
    ):
        self.position = position
        self.observations = observations
        self.density = density
        self.support = support
        self.kwargs = kwargs
        self.sub_vars = sub_vars
        self.ax = ax
        self.group_key = group_key


def compute_violin_kdes(
    plotter, width, color, fill, linecolor, linewidth, kde_kws, plot_kws
):
    """Compute KDEs for all violins in the plot.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    width : float
        Width of the violin elements.
    color : color
        Base color for violins.
    fill : bool
        Whether to fill the violins.
    linecolor : color
        Edge color for violins.
    linewidth : float
        Line width for violin edges.
    kde_kws : dict
        Keywords for KDE computation.
    plot_kws : dict
        Keywords for violin patches.

    Returns
    -------
    list of ViolinData
        List of violin data objects.

    """
    iter_vars = [plotter.orient, "hue"]
    value_var = "x" if plotter.orient == "y" else "y"

    kde = KDE(**kde_kws)
    violin_data = []

    for sub_vars, sub_data in plotter.iter_data(
        iter_vars, from_comp_data=True, allow_empty=False
    ):
        sub_data["weight"] = sub_data.get("weights", 1)
        stat_data = kde._transform(sub_data, value_var, [])

        maincolor = plotter._hue_map(sub_vars["hue"]) if "hue" in sub_vars else color
        if not fill:
            edge_color = maincolor
            face_color = "none"
        else:
            face_color = maincolor
            edge_color = linecolor

        default_kws = dict(
            facecolor=face_color,
            edgecolor=edge_color,
            linewidth=linewidth,
        )

        violin_data.append(ViolinData(
            position=sub_vars[plotter.orient],
            observations=sub_data[value_var],
            density=stat_data["density"],
            support=stat_data[value_var],
            kwargs={**default_kws, **plot_kws},
            sub_vars=sub_vars,
            ax=plotter._get_axes(sub_vars),
        ))

    return violin_data


def compute_normalization_stats(violin_data, orient, common_norm):
    """Compute normalization statistics across violins.

    Parameters
    ----------
    violin_data : list of ViolinData
        List of violin data objects.
    orient : str
        Plot orientation ("x" or "y").
    common_norm : bool
        Whether to normalize across all violins or within groups.

    Returns
    -------
    max_density : dict
        Maximum density values for each group.
    max_count : dict
        Maximum observation counts for each group.

    """
    def _group_key(sub_vars):
        return tuple((k, v) for k, v in sub_vars.items() if k != orient)

    for v in violin_data:
        v.group_key = _group_key(v.sub_vars)

    group_keys = [v.group_key for v in violin_data]

    if common_norm:
        common_max_density = np.nanmax([v.density.max() for v in violin_data])
        common_max_count = np.nanmax([len(v.observations) for v in violin_data])
        max_density = {key: common_max_density for key in group_keys}
        max_count = {key: common_max_count for key in group_keys}
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', "All-NaN (slice|axis) encountered")
            max_density = {
                key: np.nanmax([
                    v.density.max() for v in violin_data
                    if v.group_key == key
                ]) for key in group_keys
            }
        max_count = {
            key: np.nanmax([
                len(v.observations) for v in violin_data
                if v.group_key == key
            ]) for key in group_keys
        }

    return max_density, max_count


def compute_violin_spans(
    violin, width, native_width, density_norm,
    max_density, max_count, split, hue_levels
):
    """Compute the horizontal/vertical spans for each violin.

    Parameters
    ----------
    violin : ViolinData
        Violin data object.
    width : float
        Base width parameter.
    native_width : float
        Native width for plot elements.
    density_norm : str
        Normalization method ("area", "count", "width").
    max_density : dict
        Maximum density values for normalization.
    max_count : dict
        Maximum count values for normalization.
    split : bool
        Whether this is a split violin.
    hue_levels : list
        List of hue levels for split determination.

    Returns
    -------
    span : ndarray
        Span values along the density axis.
    offsets : tuple
        (left/right or top/bottom) offsets for violin placement.

    """
    real_width = width * native_width
    hw = real_width / 2
    peak_density = violin.density.max()

    if np.isnan(peak_density):
        span = np.ones_like(violin.density)
    elif density_norm == "area":
        span = violin.density / max_density[violin.group_key]
    elif density_norm == "count":
        count = len(violin.observations)
        span = violin.density / peak_density * (count / max_count[violin.group_key])
    elif density_norm == "width":
        span = violin.density / peak_density

    span = span * hw * (2 if split else 1)

    # Determine offsets for split violins
    if hue_levels is not None and violin.sub_vars.get("hue") is not None:
        right_side = hue_levels.index(violin.sub_vars["hue"]) % 2
    else:
        right_side = 0

    if split:
        offsets = (hw, span - hw) if right_side else (span - hw, hw)
    else:
        offsets = span, span

    return span, offsets


def draw_inner_quartiles(ax, orient, positions, values, color, linewidth, inner_kws):
    """Draw quartile lines inside violins.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to draw on.
    orient : str
        Plot orientation ("x" or "y").
    positions : float
        Position on the categorical axis.
    values : ndarray
        Value array for the group.
    color : color
        Color for the lines.
    linewidth : float
        Line width.
    inner_kws : dict
        Additional keywords for the lines.

    """
    line_kws = dict(
        color=color, linewidth=linewidth * 1.5,
        solid_capstyle="butt",
    )
    line_kws.update(inner_kws)

    if values.notnull().any():
        quartiles = np.nanpercentile(values, [25, 50, 75])
        # Draw horizontal/vertical lines for each quartile (not a single range)
        span = .015 * linewidth * 3
        if orient == "x":
            for q in quartiles:
                ax.plot(
                    [positions - span, positions + span], [q, q],
                    **line_kws
                )
        else:
            for q in quartiles:
                ax.plot(
                    [q, q], [positions - span, positions + span],
                    **line_kws
                )


def draw_inner_points(ax, orient, positions, values, color, linewidth, inner_kws):
    """Draw individual points inside violins.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to draw on.
    orient : str
        Plot orientation ("x" or "y").
    positions : float
        Position on the categorical axis.
    values : ndarray
        Value array for the group.
    color : color
        Color for the points.
    linewidth : float
        Line width (for marker size).
    inner_kws : dict
        Additional keywords for the points.

    """
    scatter_kws = dict(
        marker="o", color=color,
        s=linewidth ** 2 * 2,
        edgecolor=color, linewidth=linewidth / 2,
    )
    scatter_kws.update(inner_kws)

    vals = values.dropna()
    if vals.empty:
        return

    if orient == "x":
        points = ax.scatter(
            np.full_like(vals, positions), vals,
            zorder=2, **scatter_kws
        )
    else:
        points = ax.scatter(
            vals, np.full_like(vals, positions),
            zorder=2, **scatter_kws
        )
    points.set_facecolors([color])


def draw_inner_sticks(ax, orient, positions, values, color, linewidth, inner_kws):
    """Draw stick (rug) lines inside violins.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to draw on.
    orient : str
        Plot orientation ("x" or "y").
    positions : float
        Position on the categorical axis.
    values : ndarray
        Value array for the group.
    color : color
        Color for the lines.
    linewidth : float
        Line width.
    inner_kws : dict
        Additional keywords for the lines.

    """
    from matplotlib.collections import LineCollection

    line_kws = dict(
        colors=color, linewidth=linewidth / 2)
    line_kws.update(inner_kws)

    vals = values.dropna()
    if vals.empty:
        return

    if orient == "x":
        segs = [[[positions - .01, val], [positions + .01, val]] for val in vals]
    else:
        segs = [[[val, positions - .01], [val, positions + .01]] for val in vals]

    ax.add_collection(LineCollection(segs, **line_kws))


def draw_inner_box(
    ax, orient, positions, values, color, linewidth,
    box_width, whis_width, marker, inner_kws
):
    """Draw mini boxplot inside violins.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to draw on.
    orient : str
        Plot orientation ("x" or "y").
    positions : float
        Position on the categorical axis.
    values : ndarray
        Value array for the group.
    color : color
        Color for the boxplot elements.
    linewidth : float
        Line width.
    box_width : float
        Width of the inner box.
    whis_width : float
        Width of the whisker caps.
    marker : str
        Marker style for median.
    inner_kws : dict
        Additional keywords for plot elements.

    """
    line_kws = dict(
        color=color,
        linewidth=linewidth,
        solid_capstyle="butt",
    )
    line_kws.update(inner_kws)

    if values.notnull().any():
        stats = mpl.cbook.boxplot_stats(values.dropna())[0]
        med = stats["med"]
        q1, q3 = stats["q1"], stats["q3"]
        whislo, whishi = stats["whislo"], stats["whishi"]

        offset = .0075
        if orient == "x":
            ax.plot(
                [positions - box_width / 2 + offset, positions + box_width / 2],
                [med, med],
                **line_kws
            )
            ax.plot(
                [positions - box_width / 2, positions + box_width / 2],
                [q1, q1],
                **line_kws
            )
            ax.plot(
                [positions - box_width / 2, positions + box_width / 2],
                [q3, q3],
                **line_kws
            )
            ax.plot(
                [positions - box_width / 2, positions - box_width / 2],
                [q1, q3],
                **line_kws
            )
            ax.plot(
                [positions + box_width / 2, positions + box_width / 2],
                [q1, q3],
                **line_kws
            )
            ax.plot(
                [positions, positions],
                [q3, whishi],
                **line_kws
            )
            ax.plot(
                [positions, positions],
                [q1, whislo],
                **line_kws
            )
            ax.plot(
                [positions - whis_width / 2, positions + whis_width / 2],
                [whishi, whishi],
                **line_kws
            )
            ax.plot(
                [positions - whis_width / 2, positions + whis_width / 2],
                [whislo, whislo],
                **line_kws
            )
        else:
            ax.plot(
                [med, med],
                [positions - box_width / 2 + offset, positions + box_width / 2],
                **line_kws
            )
            ax.plot(
                [q1, q1],
                [positions - box_width / 2, positions + box_width / 2],
                **line_kws
            )
            ax.plot(
                [q3, q3],
                [positions - box_width / 2, positions + box_width / 2],
                **line_kws
            )
            ax.plot(
                [q1, q3],
                [positions - box_width / 2, positions - box_width / 2],
                **line_kws
            )
            ax.plot(
                [q1, q3],
                [positions + box_width / 2, positions + box_width / 2],
                **line_kws
            )
            ax.plot(
                [q3, whishi],
                [positions, positions],
                **line_kws
            )
            ax.plot(
                [q1, whislo],
                [positions, positions],
                **line_kws
            )
            ax.plot(
                [whishi, whishi],
                [positions - whis_width / 2, positions + whis_width / 2],
                **line_kws
            )
            ax.plot(
                [whislo, whislo],
                [positions - whis_width / 2, positions + whis_width / 2],
                **line_kws
            )


_inner_plotters = {
    "box": draw_inner_box,
    "quart": draw_inner_quartiles,
    "point": draw_inner_points,
    "points": draw_inner_points,
    "stick": draw_inner_sticks,
    "sticks": draw_inner_sticks,
}
