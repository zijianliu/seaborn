# flake8: noqa
"""
Statistical plotting utilities for categorical plots.

This module contains functionality for plots that involve statistical
aggregation, such as pointplots and barplots, including error bar handling
and aggregation utilities.
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.cbook import normalize_kwargs
from matplotlib.collections import PathCollection

from seaborn._compat import groupby_apply_include_groups
from seaborn.utils import _get_transform_functions


# ---------------------------------------------------------------------------- #
# Aggregation utilities
# ---------------------------------------------------------------------------- #

def aggregate_by_category(
    data, orient, aggregator, base_positions=None, from_comp_data=False
):
    """Aggregate data by categorical variable.

    Parameters
    ----------
    data : DataFrame
        Input data to aggregate.
    orient : str
        Orientation ("x" or "y").
    aggregator : EstimateAggregator
        Aggregator object with __call__ method.
    base_positions : list, optional
        Base positions for reindexing.
    from_comp_data : bool, optional
        Whether using computed (transformed) data.

    Returns
    -------
    DataFrame
        Aggregated data with statistics.

    """
    agg_var = "x" if orient == "y" else "y"

    if data.empty:
        return data

    if base_positions is None:
        base_positions = sorted(data[orient].unique())

    agg_data = (
        data
        .groupby(orient)
        .apply(aggregator, agg_var, **groupby_apply_include_groups(False))
        .reindex(pd.Index(base_positions, name=orient))
        .reset_index()
    )

    return agg_data


# ---------------------------------------------------------------------------- #
# Error bar plotting
# ---------------------------------------------------------------------------- #

def get_errorbar_transforms(ax, orient):
    """Get transform functions for error bar plotting.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    orient : str
        Orientation ("x" or "y").

    Returns
    -------
    tuple
        (cat_transform, val_transform, cat_inv, val_inv)
        Transform functions and inverses.

    """
    cat_fwd, cat_inv = _get_transform_functions(ax, orient)
    val_var = "x" if orient == "y" else "y"
    val_fwd, val_inv = _get_transform_functions(ax, val_var)
    return cat_fwd, val_fwd, cat_inv, val_inv


def plot_errorbars(ax, data, orient, capsize, err_kws):
    """Plot error bars on an axis.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes to draw on.
    data : DataFrame
        Data containing mean, error range (ci/err) columns.
    orient : str
        Orientation ("x" or "y").
    capsize : float
        Size of error bar caps.
    err_kws : dict
        Keywords for error bar lines.

    """
    if data.empty:
        return

    agg_var = "x" if orient == "y" else "y"
    cat_fwd, val_fwd, cat_inv, val_inv = get_errorbar_transforms(ax, orient)

    # Get range columns (ci or se/sd)
    range_cols = [c for c in ["ci_min", "ci_max", "se_min", "se_max"] if c in data]
    if not range_cols:
        return

    err_min, err_max = range_cols

    # Skip entries without error information
    to_draw = data[[agg_var, err_min, err_max]].notnull().all(axis=1)
    if not to_draw.any():
        return

    # Coordinate arrays
    x = cat_fwd(data.loc[to_draw, orient].to_numpy())
    y = val_fwd(data.loc[to_draw, agg_var].to_numpy())
    y_low = val_fwd(data.loc[to_draw, err_min].to_numpy())
    y_high = val_fwd(data.loc[to_draw, err_max].to_numpy())

    # Plot main error bar lines
    errs = val_inv(np.vstack([y - y_low, y_high - y]))
    if orient == "y":
        x, y = y, x
        errs = errs.T

    # Get line kwargs
    err_kws.setdefault("zorder", 10)
    line_kws = err_kws.copy()
    for artist_name in ["elinewidth", "ecolor"]:
        if artist_name in line_kws:
            line_kws.pop(artist_name)

    ax.errorbar(x, y, yerr=errs, fmt="none", capsize=capsize, **line_kws)


# ---------------------------------------------------------------------------- #
# Point plot utilities
# ---------------------------------------------------------------------------- #

def setup_point_plot_defaults(plot_kws):
    """Set up default parameters for point plots.

    Parameters
    ----------
    plot_kws : dict
        User-provided plotting keywords.

    Returns
    -------
    dict
        Normalized plot keywords with defaults applied.

    """
    plot_kws = normalize_kwargs(plot_kws, mpl.lines.Line2D)
    
    # Handle matplotlib's special <default> marker values
    if "linestyle" in plot_kws and str(plot_kws["linestyle"]) == "<default>":
        plot_kws["linestyle"] = mpl.rcParams["lines.linestyle"]
    else:
        plot_kws.setdefault("linestyle", mpl.rcParams["lines.linestyle"])
    
    plot_kws.setdefault("linewidth", mpl.rcParams["lines.linewidth"] * 1.8)
    plot_kws.setdefault("markeredgewidth", plot_kws["linewidth"] * 0.75)
    plot_kws.setdefault("markersize", plot_kws["linewidth"] * np.sqrt(2 * np.pi))
    return plot_kws


def get_point_plot_positions(ax, orient, base_positions, var_type="categorical"):
    """Get positions for point plot elements.

    Parameters
    ----------
    ax : Axes
        Matplotlib axes.
    orient : str
        Orientation ("x" or "y").
    base_positions : list
        Base positions from variable levels.
    var_type : str, optional
        Variable type ("categorical" or "numeric").

    Returns
    -------
    ndarray
        Transformed positions.

    """
    ori_axis = getattr(ax, f"{orient}axis")
    transform, _ = _get_transform_functions(ax, orient)

    if var_type == "categorical":
        # For categorical, use integer positions
        positions = transform(ori_axis.convert_units(base_positions))
    else:
        positions = transform(ori_axis.convert_units(base_positions))

    return positions


def apply_point_dodge(data, orient, sub_vars, hue_map, dodge, native_width):
    """Apply dodge adjustment to point plot positions.

    Parameters
    ----------
    data : DataFrame
        Aggregated point data.
    orient : str
        Orientation ("x" or "y").
    sub_vars : dict
        Subset variables including hue.
    hue_map : HueMapping
        Hue mapping object with levels.
    dodge : bool or float
        Dodge amount or boolean indicating whether to dodge.
    native_width : float
        Native width for plot elements.

    Returns
    -------
    DataFrame
        Data with dodged positions.

    """
    if not dodge:
        return data

    n_hue_levels = 0 if hue_map.levels is None else len(hue_map.levels)

    if dodge is True:
        dodge = .025 * n_hue_levels

    if "hue" in sub_vars and n_hue_levels > 1:
        hue_idx = hue_map.levels.index(sub_vars["hue"])
        step_size = dodge / (n_hue_levels - 1)
        offset = -dodge / 2 + step_size * hue_idx
        data[orient] += offset * native_width

    return data


# ---------------------------------------------------------------------------- #
# Bar plot utilities
# ---------------------------------------------------------------------------- #

def prepare_bar_widths(n_levels, n_hue_levels, width, dodge):
    """Calculate bar widths with dodging.

    Parameters
    ----------
    n_levels : int
        Number of categorical levels.
    n_hue_levels : int
        Number of hue levels.
    width : float
        Base width parameter.
    dodge : bool
        Whether to apply dodging.

    Returns
    -------
    float or list of float
        Bar widths.

    """
    if dodge and n_hue_levels:
        bar_width = width / n_hue_levels
    else:
        bar_width = width
    return bar_width


def get_bar_bottom(agg_data, orient, bottom=None):
    """Get bottom positions for stacked bars.

    Parameters
    ----------
    agg_data : DataFrame
        Aggregated bar data.
    orient : str
        Orientation ("x" or "y").
    bottom : float or Series, optional
        Starting height for bars.

    Returns
    -------
    ndarray
        Bottom positions for each bar.

    """
    if bottom is None:
        return np.zeros(len(agg_data))

    if isinstance(bottom, pd.Series):
        bottom = bottom.reindex(agg_data[orient]).to_numpy()

    return np.asarray(bottom)


def align_bar_dodge(
    agg_data, orient, sub_vars, hue_map, bar_width, width, native_width
):
    """Align bar positions with dodging.

    Parameters
    ----------
    agg_data : DataFrame
        Aggregated bar data.
    orient : str
        Orientation ("x" or "y").
    sub_vars : dict
        Subset variables.
    hue_map : HueMapping
        Hue mapping with levels.
    bar_width : float
        Individual bar width.
    width : float
        Total width per category.
    native_width : float
        Native width for plot elements.

    Returns
    -------
    DataFrame
        Bar data with aligned positions.

    """
    bar_data = agg_data.copy()
    bar_data["width"] = bar_width

    n_hue_levels = 0 if hue_map.levels is None else len(hue_map.levels)

    if "hue" in sub_vars and n_hue_levels > 1:
        hue_idx = hue_map.levels.index(sub_vars["hue"])
        offsets = bar_width * hue_idx - width / 2 + bar_width / 2
        bar_data[orient] += offsets * native_width

    return bar_data


# ---------------------------------------------------------------------------- #
# Semantic mapping utilities
# ---------------------------------------------------------------------------- #

def map_property_with_hue(plotter, prop_name, values, fallback, plot_kws):
    """Map a plot property across hue levels.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    prop_name : str
        Name of the property (e.g., "marker", "linestyle").
    values : variable
        User-provided values for the property.
    fallback : variable
        Fallback value if none provided.
    plot_kws : dict
        Plot keywords to update.

    Returns
    -------
    dict
        Mapping from hue levels to property values.

    """
    # Handle seaborn's Default sentinel type
    from seaborn._core.typing import Default
    if isinstance(values, Default):
        values = None

    lookup_table = plotter._hue_map.lookup_table
    if lookup_table is None:
        n_colors = 0
    else:
        n_colors = len(lookup_table)

    # Get the base value
    if values is None:
        val = plot_kws.get(prop_name, fallback)
    else:
        val = values

    if n_colors == 0:
        return {None: val}

    if isinstance(val, str) or not np.iterable(val):
        vals = [val] * n_colors
    elif len(val) < n_colors:
        vals = [x for _, x in zip(range(n_colors), val)]
    elif len(val) > n_colors:
        vals = val[:n_colors]
    else:
        vals = val

    levels = plotter._hue_map.levels
    prop_map = dict(zip(levels, vals))
    # Always add None key as fallback for cases where hue semantic variable
    # has a different internal name in wide-form data iteration
    if all(v == vals[0] for v in vals):
        prop_map[None] = vals[0]
    return prop_map
