# flake8: noqa
"""
Boxplot and Boxenplot specific utilities.

This module contains functionality specific to boxplots and boxenplots,
including statistical computations and plot element positioning.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.cbook import normalize_kwargs

from seaborn._statistics import LetterValues
from seaborn.utils import _check_argument, _get_transform_functions


# ---------------------------------------------------------------------------- #
# Boxplot utilities
# ---------------------------------------------------------------------------- #

def compute_boxplot_stats(value_data, positions, whis, bootstrap):
    """Compute boxplot statistics from grouped value data.

    Parameters
    ----------
    value_data : list of ndarray
        List of value arrays for each category.
    positions : list of float
        Positions on the categorical axis.
    whis : float
        Whisker length as multiple of IQR.
    bootstrap : bool or int
        Whether to bootstrap the notch calculation.

    Returns
    -------
    DataFrame
        DataFrame containing boxplot statistics.

    """
    stats = pd.DataFrame(
        mpl.cbook.boxplot_stats(value_data, whis=whis, bootstrap=bootstrap)
    )
    stats["positions"] = positions
    return stats


def transform_boxplot_stats(ax, stats, value_var, invert=True):
    """Transform boxplot statistics according to axis scale.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes with scale information.
    stats : DataFrame
        Boxplot statistics to transform.
    value_var : str
        Name of the value variable ("x" or "y").
    invert : bool, optional
        If True, invert the scale transformation.

    Returns
    -------
    DataFrame
        Transformed boxplot statistics.

    """
    _, inv = _get_transform_functions(ax, value_var)
    stats_cols = ["mean", "med", "q1", "q3", "cilo", "cihi", "whislo", "whishi"]
    for col in stats_cols:
        if col in stats:
            stats[col] = inv(stats[col])
    if "fliers" in stats:
        stats["fliers"] = stats["fliers"].map(inv)
    return stats


def get_box_artists(fill):
    """Get the appropriate box artist class based on fill setting.

    Parameters
    ----------
    fill : bool
        Whether boxes should be filled.

    Returns
    -------
    type
        Matplotlib artist class for boxes.

    """
    return mpl.patches.Rectangle if fill else mpl.lines.Line2D


def prepare_boxplot_kwargs(
    fill, maincolor, linecolor, linewidth, element_props,
    stats, positions, widths, plot_kws, orientation
):
    """Prepare keyword arguments for matplotlib boxplot/bxp function.

    Parameters
    ----------
    fill : bool
        Whether boxes are filled.
    maincolor : color
        Main color for boxes.
    linecolor : color
        Color for line elements.
    linewidth : float
        Line width for plot elements.
    element_props : dict
        Properties for each boxplot element (box, median, etc.).
    stats : DataFrame
        Boxplot statistics.
    positions : list of float
        Positions on the categorical axis.
    widths : list of float
        Widths of each box.
    plot_kws : dict
        Additional user-provided keywords.
    orientation : str
        Plot orientation ("vertical" or "horizontal").

    Returns
    -------
    dict
        Complete kwargs for ax.bxp().

    """
    if fill:
        boxprops = {"facecolor": maincolor, "edgecolor": linecolor, **element_props["box"]}
        medianprops = {"color": linecolor, **element_props["median"]}
        whiskerprops = {"color": linecolor, **element_props["whisker"]}
        flierprops = {"markeredgecolor": linecolor, **element_props["flier"]}
        capprops = {"color": linecolor, **element_props["cap"]}
    else:
        boxprops = {"color": maincolor, **element_props["box"]}
        medianprops = {"color": maincolor, **element_props["median"]}
        whiskerprops = {"color": maincolor, **element_props["whisker"]}
        flierprops = {"markeredgecolor": maincolor, **element_props["flier"]}
        capprops = {"color": maincolor, **element_props["cap"]}

    if linewidth is not None:
        for prop_dict in [boxprops, medianprops, whiskerprops, capprops]:
            prop_dict.setdefault("linewidth", linewidth)

    linear_orient_scale = False  # TODO compute based on axis scale

    default_kws = dict(
        bxpstats=stats.to_dict("records"),
        positions=positions,
        widths=widths,
        patch_artist=fill,
        manage_ticks=False,
        boxprops=boxprops,
        medianprops=medianprops,
        whiskerprops=whiskerprops,
        flierprops=flierprops,
        capprops=capprops,
    )

    # Handle matplotlib version differences
    from seaborn.utils import _version_predates
    if _version_predates(mpl, "3.10.0"):
        default_kws["vert"] = orientation == "vertical"
    else:
        default_kws["orientation"] = orientation

    # Handle capwidths parameter
    if not _version_predates(mpl, "3.6.0"):
        default_kws["capwidths"] = 0.5 * np.asarray(widths)

    return {**default_kws, **plot_kws}


# ---------------------------------------------------------------------------- #
# Boxenplot utilities
# ---------------------------------------------------------------------------- #

def get_boxen_level_info(order, plotter):
    """Get level information for letter-value plots.

    Parameters
    ----------
    order : list
        Order of hue levels.
    plotter : _CategoricalPlotter
        The plotter instance.

    Returns
    -------
    dict
        Level information for boxen plotting.

    """
    def _get_level_info(df):
        levels = df["level"].values
        level_info = {
            "k_depth": len(set(levels)),
            "max_level": max(levels),
            "min_level": min(levels),
        }
        return pd.Series(level_info)

    level_data = (
        order
        .to_frame()
        .merge(plotter.plot_data, on=plotter.orient)
        .groupby(plotter.orient)
        .apply(_get_level_info)
        .reset_index()
    )
    return level_data


def prepare_boxen_widths(
    level_data, order, plotter, width_method="exponential", k_depth="proportion"
):
    """Prepare width data for boxenplot elements.

    Parameters
    ----------
    level_data : DataFrame
        Level information from get_boxen_level_info.
    order : Index
        Order of categorical levels.
    plotter : _CategoricalPlotter
        The plotter instance.
    width_method : str, optional
        Method for determining width ("exponential", "linear", "area").
    k_depth : str, optional
        Method for determining number of levels.

    Returns
    -------
    DataFrame
        Data with width information for each level.

    """
    _check_argument("width_method", ["exponential", "linear", "area"], width_method)

    max_level = level_data["max_level"].max()
    min_level = level_data["min_level"].min()
    n_levels = max_level - min_level + 1

    if width_method == "exponential":
        all_widths = 2 ** np.arange(n_levels)
    elif width_method == "linear":
        all_widths = np.arange(1, n_levels + 1)
    elif width_method == "area":
        all_widths = np.sqrt(np.arange(1, n_levels + 1))

    all_widths = all_widths / all_widths.max()

    level_map = dict(zip(range(min_level, max_level + 1), all_widths))
    level_data["rel_width"] = level_data["max_level"].map(level_map)

    if width_method in ("linear", "area"):
        if k_depth == "proportion":
            level_data["rel_width"] /= level_data["k_depth"]
        elif k_depth == "trustworthy":
            level_data["rel_width"] /= level_data["k_depth"].max()

    widths = (
        order
        .to_frame()
        .merge(level_data[[plotter.orient, "rel_width"]], on=plotter.orient)
        ["rel_width"]
    )
    return widths


def scale_boxen_offsets(offset_data, width, base_width, gap):
    """Scale offsets and widths for boxenplot elements.

    Parameters
    ----------
    offset_data : DataFrame
        Data with offset information.
    width : float
        Base width parameter.
    base_width : float
        Native width for plot elements.
    gap : float
        Gap between elements.

    Returns
    -------
    DataFrame
        Modified offset_data with scaled widths and edges.

    """
    offset_data["width"] *= width * base_width
    offset_data["offsets"] *= width * base_width
    offset_data["edge"] = offset_data[["center", "offsets"]].sum(axis=1)
    if gap:
        offset_data["width"] *= 1 - gap
    return offset_data


# ---------------------------------------------------------------------------- #
# Boxen container class (simplified from original)
# ---------------------------------------------------------------------------- #

class _BoxenPlotter:
    """Helper class for boxenplot letter value computations."""

    def __init__(self, k_depth, outlier_prop, trust_alpha):
        self.estimator = LetterValues(k_depth, outlier_prop, trust_alpha)

    def _single_group(self, data, value):
        """Draw boxen for a single group."""
        if data.empty:
            return None, None

        _outlier_prop = self.estimator._outlier_prop
        _k_depth = self.estimator.k_depth
        _trust_alpha = self.estimator.trust_alpha

        stats = self.estimator._calculate_percentiles(data, value)
        percentiles = self.estimator._determine_percentiles(data, stats)

        lv_box_data = self.estimator._compute_box_endpoints(data, percentiles)
        box_end_df = self.estimator._format_box_endpoints(lv_box_data, data, value)

        box_end_df["width"] = np.nan
        box_end_df["y"] = np.nan

        return box_end_df, stats
