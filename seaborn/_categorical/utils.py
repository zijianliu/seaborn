# flake8: noqa
"""
Shared utilities for categorical plots.

This module contains common functionality extracted from categorical plot
implementations to reduce code duplication and improve maintainability.
"""
from collections import namedtuple
from textwrap import dedent
import warnings
from colorsys import rgb_to_hls
from functools import partial

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.cbook import normalize_kwargs

from seaborn.utils import (
    _get_transform_functions,
    _check_argument,
    _version_predates,
)


# ---------------------------------------------------------------------------- #
# Shared data structures
# ---------------------------------------------------------------------------- #

# Container for axis orientation information
OrientInfo = namedtuple("OrientInfo", ["orient", "cat_var", "val_var", "orientation"])


# ---------------------------------------------------------------------------- #
# Orientation utilities
# ---------------------------------------------------------------------------- #

def get_orient_info(orient):
    """Get orientation-related variables and plotting info.

    Parameters
    ----------
    orient : str
        Orientation, either "x" or "y".

    Returns
    -------
    OrientInfo
        Named tuple with:
        - orient: the orientation itself
        - cat_var: the categorical axis variable ("x" or "y")
        - val_var: the value axis variable (opposite of cat_var)
        - orientation: matplotlib orientation string ("vertical" or "horizontal")

    """
    cat_var = orient
    val_var = "x" if orient == "y" else "y"
    mpl_orient = "vertical" if orient == "x" else "horizontal"
    return OrientInfo(orient, cat_var, val_var, mpl_orient)


def get_native_width(plotter):
    """Get the native width for categorical plot elements.

    This handles both categorical and numeric scale cases for the categorical axis.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance with variable type info.

    Returns
    -------
    float
        Native width for plot elements (bins or categories).

    """
    if plotter.var_types[plotter.orient] == "numeric":
        comp_data = plotter.comp_data.dropna(subset=[plotter.orient])
        if comp_data.empty:
            positions = np.array([])
        else:
            positions = comp_data[plotter.orient].unique()
        if len(positions) > 1:
            positions = np.sort(positions)
            width = positions[1:] - positions[:-1]
            width = np.append(width, width[-1])
        elif len(positions) == 1:
            width = np.array([1.0])
        else:
            width = np.array([1.0])
        native_width = width.mean()
    else:
        native_width = 1.0
    return native_width


# ---------------------------------------------------------------------------- #
# Plot property management
# ---------------------------------------------------------------------------- #

def get_element_props(plot_kws, element, artist=mpl.lines.Line2D):
    """Extract and normalize properties for a specific plot element.

    Parameters
    ----------
    plot_kws : dict
        Keyword arguments passed to the plotting function.
    element : str
        Name of the element (e.g., "box", "median", "whisker").
    artist : type
        Matplotlib artist class for kwargs normalization.

    Returns
    -------
    dict
        Normalized properties for the element.

    """
    return normalize_kwargs(plot_kws.pop(f"{element}props", {}), artist)


def get_boxplot_props(plot_kws, fill, linecolor, linewidth, fliersize):
    """Get standardized properties for boxplot elements.

    Parameters
    ----------
    plot_kws : dict
        User-provided plotting keywords.
    fill : bool
        Whether boxes are filled.
    linecolor : color
        Color for line elements (or None to use facecolor).
    linewidth : float
        Line width for plot elements.
    fliersize : float
        Marker size for outlier points.

    Returns
    -------
    dict
        Dictionary with element properties keyed by element name.

    """
    box_artist = mpl.patches.Rectangle if fill else mpl.lines.Line2D

    def _get_props(element, artist=mpl.lines.Line2D):
        return get_element_props(plot_kws, element, artist)

    props = {
        "box": _get_props("box", box_artist),
        "median": _get_props("median"),
        "whisker": _get_props("whisker"),
        "flier": _get_props("flier"),
        "cap": _get_props("cap"),
    }

    props["median"].setdefault("solid_capstyle", "butt")
    props["whisker"].setdefault("solid_capstyle", "butt")
    props["flier"].setdefault("markersize", fliersize)

    return props


# ---------------------------------------------------------------------------- #
# Data preparation utilities
# ---------------------------------------------------------------------------- #

def prepare_value_data(sub_data, orient, value_var):
    """Prepare grouped value data for statistical plotting.

    Parameters
    ----------
    sub_data : DataFrame
        Subset of data for plotting.
    orient : str
        Orientation ("x" or "y").
    value_var : str
        Name of the value variable (opposite of orient).

    Returns
    -------
    positions : ndarray
        Sorted unique positions on the categorical axis.
    value_list : list of ndarray
        List of value arrays for each category.
    groups : groupby
        Grouped data object.

    """
    groups = sub_data.groupby(orient)[value_var]
    positions = sorted(sub_data[orient].unique().astype(float))
    value_list = [x.to_numpy() for _, x in groups]
    return positions, value_list, groups


# ---------------------------------------------------------------------------- #
# Dodge and gap handling
# ---------------------------------------------------------------------------- #

def apply_dodge(plotter, data, sub_vars, dodge, width=None):
    """Apply dodge adjustment to position data.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    data : DataFrame
        DataFrame containing position data to adjust.
    sub_vars : dict
        Subset variables including hue.
    dodge : bool or float
        Whether to apply dodging. If a float, use as the dodge amount.
    width : float, optional
        Custom width for dodge calculation.

    Returns
    -------
    DataFrame
        Modified DataFrame with adjusted positions.

    """
    if not dodge:
        return data

    if width is None:
        width = get_native_width(plotter)

    n_hue_levels = 0 if plotter._hue_map.levels is None else len(plotter._hue_map.levels)

    if dodge is True:
        dodge = .025 * n_hue_levels

    if "hue" in sub_vars and plotter._dodge_needed():
        hue_idx = plotter._hue_map.levels.index(sub_vars["hue"])
        step_size = dodge / (n_hue_levels - 1)
        offset = -dodge / 2 + step_size * hue_idx
        data[plotter.orient] += offset * width

    return data


# ---------------------------------------------------------------------------- #
# Scale transformation utilities
# ---------------------------------------------------------------------------- #

def invert_scale(plotter, ax, data, vars=("x", "y")):
    """Invert data coordinates according to axis scale.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    ax : Axes
        Matplotlib axes with scale information.
    data : DataFrame
        Data containing coordinates to invert.
    vars : tuple, optional
        Variables to invert (default: ("x", "y")).

    Returns
    -------
    DataFrame
        Data with inverted coordinates.

    """
    for var in vars:
        if var not in data:
            continue
        _, inv = _get_transform_functions(ax, var)
        data[var] = inv(data[var])
    return data


# ---------------------------------------------------------------------------- #
# Color handling utilities
# ---------------------------------------------------------------------------- #

def get_element_colors(plotter, sub_vars, fill, color, linecolor):
    """Get face and edge colors for plot elements.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    sub_vars : dict
        Subset variables including hue.
    fill : bool
        Whether elements are filled.
    color : color
        Base color for the element.
    linecolor : color
        Line color for the element (or "auto").

    Returns
    -------
    tuple
        (facecolor, edgecolor) for the plot element.

    """
    maincolor = plotter._hue_map(sub_vars["hue"]) if "hue" in sub_vars else color

    if not fill:
        facecolor = "none"
        edgecolor = maincolor if linecolor is None else linecolor
    else:
        facecolor = maincolor
        edgecolor = linecolor

    if linecolor == "auto":
        # Note: this assumes maincolor is in RGB and not "none"
        rgb = mpl.colors.to_rgb(maincolor)
        lum = rgb_to_hls(*rgb)[1]
        if lum > 0.5:
            edgecolor = (0, 0, 0)
        else:
            edgecolor = (1, 1, 1)

    return facecolor, edgecolor


# ---------------------------------------------------------------------------- #
# Line width defaults
# ---------------------------------------------------------------------------- #

def infer_linewidth(fill, fill_linewidth_factor=1.25, line_linewidth_factor=1.0):
    """Infer appropriate line width based on fill state and rcParams.

    Parameters
    ----------
    fill : bool
        Whether plot elements are filled.
    fill_linewidth_factor : float, optional
        Factor to apply to patch.linewidth when fill is True.
    line_linewidth_factor : float, optional
        Factor to apply to lines.linewidth when fill is False.

    Returns
    -------
    float
        Calculated line width.

    """
    if fill:
        linewidth = fill_linewidth_factor * mpl.rcParams["patch.linewidth"]
    else:
        linewidth = line_linewidth_factor * mpl.rcParams["lines.linewidth"]
    return linewidth


# ---------------------------------------------------------------------------- #
# Legend configuration
# ---------------------------------------------------------------------------- #

def configure_legend(plotter, ax, func, common_kws=None, semantic_kws=None):
    """Add a legend to the plot with hue-based semantics.

    Parameters
    ----------
    plotter : _CategoricalPlotter
        The plotter instance.
    ax : Axes
        Matplotlib axes to add legend to.
    func : callable
        Function that creates legend artists (proxy artists).
    common_kws : dict, optional
        Common keywords for all legend entries.
    semantic_kws : dict, optional
        Semantic-specific keywords (e.g., {"hue": {"marker": markers}}).

    """
    if common_kws is None:
        common_kws = {}
    if semantic_kws is None:
        semantic_kws = {}
    if plotter._redundant_hue:
        plotter.legend = False

    handles, labels = ax.get_legend_handles_labels()
    if "hue" in plotter.variables and handles:
        handles, labels = plotter._hue_map.legend_entries(handles, labels)
        for i, (color, val) in enumerate(zip(plotter._hue_map.lookup_table, labels)):
            kws = common_kws.copy()
            for attr, maps in semantic_kws.items():
                if attr not in plotter.variables:
                    continue
                for prop, levels in maps.items():
                    kws[prop] = levels[val]
            if plotter.legend:
                try:
                    artist = func(color, label=val, **kws)
                except Exception:
                    artist = func(color, **kws)
                    artist.set_label(val)
                handles[i] = artist
        if plotter.legend is True or mpl.rcParams["legend.frameon"]:
            legend = ax.legend(handles, labels, loc="best", frameon=True)
        elif plotter.legend is False:
            try:
                ax.legend_.remove()
            except AttributeError:
                pass
        else:
            loc = plotter.legend
            legend = ax.legend(handles, labels, loc=loc, frameon=False)
        try:
            legend.set_zorder(1)
        except AttributeError:
            pass
