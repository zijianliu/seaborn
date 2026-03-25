from functools import partial
import warnings

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.cbook import normalize_kwargs

from ._base import (
    VectorPlotter,
)
from .utils import (
    adjust_legend_subtitles,
    _default_color,
    _deprecate_ci,
    _get_transform_functions,
    _scatter_legend_artist,
)
from ._compat import groupby_apply_include_groups
from ._statistics import EstimateAggregator, WeightedAggregator
from .axisgrid import FacetGrid, _facet_docs
from ._docstrings import DocstringComponents, _core_docs


__all__ = ["relplot", "scatterplot", "lineplot"]


_relational_narrative = DocstringComponents(dict(

    # ---  Introductory prose
    main_api="""
The relationship between `x` and `y` can be shown for different subsets
of the data using the `hue`, `size`, and `style` parameters. These
parameters control what visual semantics are used to identify the different
subsets. It is possible to show up to three dimensions independently by
using all three semantic types, but this style of plot can be hard to
interpret and is often ineffective. Using redundant semantics (i.e. both
`hue` and `style` for the same variable) can be helpful for making
graphics more accessible.

See the :ref:`tutorial <relational_tutorial>` for more information.
    """,

    relational_semantic="""
The default treatment of the `hue` (and to a lesser extent, `size`)
semantic, if present, depends on whether the variable is inferred to
represent "numeric" or "categorical" data. In particular, numeric variables
are represented with a sequential colormap by default, and the legend
entries show regular "ticks" with values that may or may not exist in the
data. This behavior can be controlled through various parameters, as
described and illustrated below.
    """,
))

_relational_docs = dict(

    # --- Shared function parameters
    data_vars="""
x, y : names of variables in `data` or vector data
    Input data variables; must be numeric. Can pass data directly or
    reference columns in `data`.
    """,
    data="""
data : DataFrame, array, or list of arrays
    Input data structure. If `x` and `y` are specified as names, this
    should be a "long-form" DataFrame containing those columns. Otherwise
    it is treated as "wide-form" data and grouping variables are ignored.
    See the examples for the various ways this parameter can be specified
    and the different effects of each.
    """,
    palette="""
palette : string, list, dict, or matplotlib colormap
    An object that determines how colors are chosen when `hue` is used.
    It can be the name of a seaborn palette or matplotlib colormap, a list
    of colors (anything matplotlib understands), a dict mapping levels
    of the `hue` variable to colors, or a matplotlib colormap object.
    """,
    hue_order="""
hue_order : list
    Specified order for the appearance of the `hue` variable levels,
    otherwise they are determined from the data. Not relevant when the
    `hue` variable is numeric.
    """,
    hue_norm="""
hue_norm : tuple or :class:`matplotlib.colors.Normalize` object
    Normalization in data units for colormap applied to the `hue`
    variable when it is numeric. Not relevant if `hue` is categorical.
    """,
    sizes="""
sizes : list, dict, or tuple
    An object that determines how sizes are chosen when `size` is used.
    List or dict arguments should provide a size for each unique data value,
    which forces a categorical interpretation. The argument may also be a
    min, max tuple.
    """,
    size_order="""
size_order : list
    Specified order for appearance of the `size` variable levels,
    otherwise they are determined from the data. Not relevant when the
    `size` variable is numeric.
    """,
    size_norm="""
size_norm : tuple or Normalize object
    Normalization in data units for scaling plot objects when the
    `size` variable is numeric.
    """,
    dashes="""
dashes : boolean, list, or dictionary
    Object determining how to draw the lines for different levels of the
    `style` variable. Setting to `True` will use default dash codes, or
    you can pass a list of dash codes or a dictionary mapping levels of the
    `style` variable to dash codes. Setting to `False` will use solid
    lines for all subsets. Dashes are specified as in matplotlib: a tuple
    of `(segment, gap)` lengths, or an empty string to draw a solid line.
    """,
    markers="""
markers : boolean, list, or dictionary
    Object determining how to draw the markers for different levels of the
    `style` variable. Setting to `True` will use default markers, or
    you can pass a list of markers or a dictionary mapping levels of the
    `style` variable to markers. Setting to `False` will draw
    marker-less lines.  Markers are specified as in matplotlib.
    """,
    style_order="""
style_order : list
    Specified order for appearance of the `style` variable levels
    otherwise they are determined from the data. Not relevant when the
    `style` variable is numeric.
    """,
    units="""
units : vector or key in `data`
    Grouping variable identifying sampling units. When used, a separate
    line will be drawn for each unit with appropriate semantics, but no
    legend entry will be added. Useful for showing distribution of
    experimental replicates when exact identities are not needed.
    """,
    estimator="""
estimator : name of pandas method or callable or None
    Method for aggregating across multiple observations of the `y`
    variable at the same `x` level. If `None`, all observations will
    be drawn.
    """,
    ci="""
ci : int or "sd" or None
    Size of the confidence interval to draw when aggregating.

    .. deprecated:: 0.12.0
        Use the new `errorbar` parameter for more flexibility.

    """,
    n_boot="""
n_boot : int
    Number of bootstraps to use for computing the confidence interval.
    """,
    seed="""
seed : int, numpy.random.Generator, or numpy.random.RandomState
    Seed or random number generator for reproducible bootstrapping.
    """,
    legend="""
legend : "auto", "brief", "full", or False
    How to draw the legend. If "brief", numeric `hue` and `size`
    variables will be represented with a sample of evenly spaced values.
    If "full", every group will get an entry in the legend. If "auto",
    choose between brief or full representation based on number of levels.
    If `False`, no legend data is added and no legend is drawn.
    """,
    ax_in="""
ax : matplotlib Axes
    Axes object to draw the plot onto, otherwise uses the current Axes.
    """,
    ax_out="""
ax : matplotlib Axes
    Returns the Axes object with the plot drawn onto it.
    """,

)


_param_docs = DocstringComponents.from_nested_components(
    core=_core_docs["params"],
    facets=DocstringComponents(_facet_docs),
    rel=DocstringComponents(_relational_docs),
    stat=DocstringComponents.from_function_params(EstimateAggregator.__init__),
)


class _RelationalPlotter(VectorPlotter):

    wide_structure = {
        "x": "@index", "y": "@values", "hue": "@columns", "style": "@columns",
    }

    # TODO where best to define default parameters?
    sort = True

    def _apply_transforms(self, ax, data):
        """Apply inverse axis scaling to coordinate variables."""
        for var in "xy":
            _, inv = _get_transform_functions(ax, var)
            for col in data.filter(regex=f"^{var}"):
                data[col] = inv(data[col])
        return data

    def _get_coordinate_vectors(self, data):
        """Extract x and y coordinate vectors from the data."""
        empty = np.full(len(data), np.nan)
        x = data.get("x", empty)
        y = data.get("y", empty)
        return x, y

    def _get_legend_artist(self):
        """Return a function to create legend artists."""
        raise NotImplementedError("Subclasses must implement _get_legend_artist")

    def _get_legend_attrs(self):
        """Return the attribute mapping for legend entries."""
        raise NotImplementedError("Subclasses must implement _get_legend_attrs")

    def _add_legend(self, ax, kws):
        """Add legend to the axes with appropriate semantics."""
        if not self.legend:
            return

        legend_artist = self._get_legend_artist()
        attrs = self._get_legend_attrs()
        self.add_legend_data(ax, legend_artist, kws, attrs)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            legend = ax.legend(title=self.legend_title)
            adjust_legend_subtitles(legend)


class _LinePlotter(_RelationalPlotter):

    _legend_attributes = ["color", "linewidth", "marker", "dashes"]

    def __init__(
        self, *,
        data=None, variables={},
        estimator=None, n_boot=None, seed=None, errorbar=None,
        sort=True, orient="x", err_style=None, err_kws=None, legend=None
    ):

        # TODO this is messy, we want the mapping to be agnostic about
        # the kind of plot to draw, but for the time being we need to set
        # this information so the SizeMapping can use it
        self._default_size_range = (
            np.r_[.5, 2] * mpl.rcParams["lines.linewidth"]
        )

        super().__init__(data=data, variables=variables)

        self.estimator = estimator
        self.errorbar = errorbar
        self.n_boot = n_boot
        self.seed = seed
        self.sort = sort
        self.orient = orient
        self.err_style = err_style
        self.err_kws = {} if err_kws is None else err_kws

        self.legend = legend

    def _get_legend_artist(self):
        """Return a function to create legend artists for lines."""
        return partial(mpl.lines.Line2D, xdata=[], ydata=[])

    def _get_legend_attrs(self):
        """Return the attribute mapping for line plot legend entries."""
        return {"hue": "color", "size": "linewidth", "style": None}

    def _prepare_plot_kwargs(self, kws):
        """Prepare and normalize matplotlib plot kwargs."""
        kws = normalize_kwargs(kws, mpl.lines.Line2D)
        kws.setdefault("markeredgewidth", 0.75)
        kws.setdefault("markeredgecolor", "w")
        return kws

    def _get_error_kwargs(self):
        """Prepare error bar/band kwargs with defaults."""
        err_kws = self.err_kws.copy()
        if self.err_style == "band":
            err_kws.setdefault("alpha", .2)
        elif self.err_style not in ("bars", None):
            err = "`err_style` must be 'band' or 'bars', not {}"
            raise ValueError(err.format(self.err_style))
        return err_kws

    def _get_aggregator(self):
        """Initialize and return the appropriate aggregator object."""
        weighted = "weight" in self.plot_data
        agg_class = WeightedAggregator if weighted else EstimateAggregator
        return agg_class(
            self.estimator, self.errorbar, n_boot=self.n_boot, seed=self.seed,
        )

    def _validate_orientation(self):
        """Validate and return orientation information."""
        orient = self.orient
        if orient not in {"x", "y"}:
            err = f"`orient` must be either 'x' or 'y', not {orient!r}."
            raise ValueError(err)
        other = {"x": "y", "y": "x"}[orient]
        return orient, other

    def _sort_subset(self, sub_data, orient, other):
        """Sort data subset if needed."""
        if self.sort:
            sort_vars = ["units", orient, other]
            sort_cols = [var for var in sort_vars if var in self.variables]
            sub_data = sub_data.sort_values(sort_cols)
        return sub_data

    def _aggregate_subset(self, sub_data, orient, other, agg):
        """Apply aggregation to the data subset."""
        if (
            self.estimator is not None
            and sub_data[orient].value_counts().max() > 1
        ):
            if "units" in self.variables:
                err = "estimator must be None when specifying units"
                raise ValueError(err)
            grouped = sub_data.groupby(orient, sort=self.sort)
            sub_data = (
                grouped
                .apply(agg, other, **groupby_apply_include_groups(False))
                .reset_index()
            )
        else:
            sub_data[f"{other}min"] = np.nan
            sub_data[f"{other}max"] = np.nan
        return sub_data

    def _draw_main_lines(self, ax, sub_data, kws):
        """Draw the main line(s) for the data subset."""
        if "units" in self.variables:
            lines = []
            for _, unit_data in sub_data.groupby("units"):
                lines.extend(ax.plot(unit_data["x"], unit_data["y"], **kws))
        else:
            lines = ax.plot(sub_data["x"], sub_data["y"], **kws)
        return lines

    def _apply_semantics_to_lines(self, lines, sub_vars):
        """Apply hue, size, and style semantics to the drawn lines."""
        for line in lines:
            if "hue" in sub_vars:
                line.set_color(self._hue_map(sub_vars["hue"]))
            if "size" in sub_vars:
                line.set_linewidth(self._size_map(sub_vars["size"]))
            if "style" in sub_vars:
                attributes = self._style_map(sub_vars["style"])
                if "dashes" in attributes:
                    line.set_dashes(attributes["dashes"])
                if "marker" in attributes:
                    line.set_marker(attributes["marker"])

    def _draw_error_visualization(
        self, ax, sub_data, orient, other, err_kws, line_color, line_alpha, line_capstyle
    ):
        """Draw error bars or bands for aggregated data."""
        if self.estimator is None or self.errorbar is None:
            return

        if self.err_style == "band":
            func = {"x": ax.fill_between, "y": ax.fill_betweenx}[orient]
            func(
                sub_data[orient],
                sub_data[f"{other}min"], sub_data[f"{other}max"],
                color=line_color, **err_kws
            )

        elif self.err_style == "bars":
            error_param = {
                f"{other}err": (
                    sub_data[other] - sub_data[f"{other}min"],
                    sub_data[f"{other}max"] - sub_data[other],
                )
            }
            ebars = ax.errorbar(
                sub_data["x"], sub_data["y"], **error_param,
                linestyle="", color=line_color, alpha=line_alpha,
                **err_kws
            )
            for obj in ebars.get_children():
                if isinstance(obj, mpl.collections.LineCollection):
                    obj.set_capstyle(line_capstyle)

    def plot(self, ax, kws):
        """Draw the plot onto an axes, passing matplotlib kwargs."""

        kws = self._prepare_plot_kwargs(kws)
        err_kws = self._get_error_kwargs()
        agg = self._get_aggregator()
        orient, other = self._validate_orientation()

        grouping_vars = "hue", "size", "style"
        for sub_vars, sub_data in self.iter_data(grouping_vars, from_comp_data=True):
            sub_data = self._sort_subset(sub_data, orient, other)
            sub_data = self._aggregate_subset(sub_data, orient, other, agg)
            sub_data = self._apply_transforms(ax, sub_data)

            lines = self._draw_main_lines(ax, sub_data, kws)
            self._apply_semantics_to_lines(lines, sub_vars)

            line = lines[-1] if lines else None
            if line:
                self._draw_error_visualization(
                    ax, sub_data, orient, other, err_kws,
                    line.get_color(), line.get_alpha(), line.get_solid_capstyle()
                )

        self._add_axis_labels(ax)
        self._add_legend(ax, kws)


class _ScatterPlotter(_RelationalPlotter):

    _legend_attributes = ["color", "s", "marker"]

    def __init__(self, *, data=None, variables={}, legend=None):

        # TODO this is messy, we want the mapping to be agnostic about
        # the kind of plot to draw, but for the time being we need to set
        # this information so the SizeMapping can use it
        self._default_size_range = (
            np.r_[.5, 2] * np.square(mpl.rcParams["lines.markersize"])
        )

        super().__init__(data=data, variables=variables)

        self.legend = legend

    def _get_legend_artist(self):
        """Return a function to create legend artists for scatter plots."""
        return _scatter_legend_artist

    def _get_legend_attrs(self):
        """Return the attribute mapping for scatter plot legend entries."""
        return {"hue": "color", "size": "s", "style": None}

    def _prepare_plot_kwargs(self, ax, kws):
        """Prepare and normalize matplotlib scatter kwargs."""
        kws = normalize_kwargs(kws, mpl.collections.PathCollection)

        if "style" in self.variables:
            example_level = self._style_map.levels[0]
            example_marker = self._style_map(example_level, "marker")
            kws.setdefault("marker", example_marker)

        m = kws.get("marker", mpl.rcParams.get("marker", "o"))
        if not isinstance(m, mpl.markers.MarkerStyle):
            m = mpl.markers.MarkerStyle(m)
        if m.is_filled():
            kws.setdefault("edgecolor", "w")

        return kws

    def _get_transformed_coordinates(self, ax, data):
        """Get x, y coordinates with axis transforms applied."""
        x, y = self._get_coordinate_vectors(data)

        _, inv_x = _get_transform_functions(ax, "x")
        _, inv_y = _get_transform_functions(ax, "y")
        x, y = inv_x(x), inv_y(y)

        return x, y

    def _apply_semantics_to_points(self, points, data):
        """Apply hue, size, and style semantics to the scatter points."""
        if "hue" in self.variables:
            points.set_facecolors(self._hue_map(data["hue"]))

        if "size" in self.variables:
            points.set_sizes(self._size_map(data["size"]))

        if "style" in self.variables:
            p = [self._style_map(val, "path") for val in data["style"]]
            points.set_paths(p)

    def _apply_default_attributes(self, points, kws):
        """Apply default attributes like linewidth if not specified."""
        if "linewidth" not in kws:
            sizes = points.get_sizes()
            linewidth = .08 * np.sqrt(np.percentile(sizes, 10))
            points.set_linewidths(linewidth)
            kws["linewidth"] = linewidth

    def plot(self, ax, kws):
        """Draw the scatter plot onto an axes, passing matplotlib kwargs."""

        data = self.comp_data.dropna()
        if data.empty:
            return

        kws = self._prepare_plot_kwargs(ax, kws)
        x, y = self._get_transformed_coordinates(ax, data)

        points = ax.scatter(x=x, y=y, **kws)

        self._apply_semantics_to_points(points, data)
        self._apply_default_attributes(points, kws)

        self._add_axis_labels(ax)
        self._add_legend(ax, kws)


def lineplot(
    data=None, *,
    x=None, y=None, hue=None, size=None, style=None, units=None, weights=None,
    palette=None, hue_order=None, hue_norm=None,
    sizes=None, size_order=None, size_norm=None,
    dashes=True, markers=None, style_order=None,
    estimator="mean", errorbar=("ci", 95), n_boot=1000, seed=None,
    orient="x", sort=True, err_style="band", err_kws=None,
    legend="auto", ci="deprecated", ax=None, **kwargs
):

    # Handle deprecation of ci parameter
    errorbar = _deprecate_ci(errorbar, ci)

    p = _LinePlotter(
        data=data,
        variables=dict(
            x=x, y=y, hue=hue, size=size, style=style, units=units, weight=weights
        ),
        estimator=estimator, n_boot=n_boot, seed=seed, errorbar=errorbar,
        sort=sort, orient=orient, err_style=err_style, err_kws=err_kws,
        legend=legend,
    )

    p.map_hue(palette=palette, order=hue_order, norm=hue_norm)
    p.map_size(sizes=sizes, order=size_order, norm=size_norm)
    p.map_style(markers=markers, dashes=dashes, order=style_order)

    if ax is None:
        ax = plt.gca()

    if "style" not in p.variables and not {"ls", "linestyle"} & set(kwargs):  # XXX
        kwargs["dashes"] = "" if dashes is None or isinstance(dashes, bool) else dashes

    if not p.has_xy_data:
        return ax

    p._attach(ax)

    # Other functions have color as an explicit param,
    # and we should probably do that here too
    color = kwargs.pop("color", kwargs.pop("c", None))
    kwargs["color"] = _default_color(ax.plot, hue, color, kwargs)

    p.plot(ax, kwargs)
    return ax


lineplot.__doc__ = """\
Draw a line plot with possibility of several semantic groupings.

{narrative.main_api}

{narrative.relational_semantic}

By default, the plot aggregates over multiple `y` values at each value of
`x` and shows an estimate of the central tendency and a confidence
interval for that estimate.

Parameters
----------
{params.core.data}
{params.core.xy}
hue : vector or key in `data`
    Grouping variable that will produce lines with different colors.
    Can be either categorical or numeric, although color mapping will
    behave differently in latter case.
size : vector or key in `data`
    Grouping variable that will produce lines with different widths.
    Can be either categorical or numeric, although size mapping will
    behave differently in latter case.
style : vector or key in `data`
    Grouping variable that will produce lines with different dashes
    and/or markers. Can have a numeric dtype but will always be treated
    as categorical.
{params.rel.units}
weights : vector or key in `data`
    Data values or column used to compute weighted estimation.
    Note that use of weights currently limits the choice of statistics
    to a 'mean' estimator and 'ci' errorbar.
{params.core.palette}
{params.core.hue_order}
{params.core.hue_norm}
{params.rel.sizes}
{params.rel.size_order}
{params.rel.size_norm}
{params.rel.dashes}
{params.rel.markers}
{params.rel.style_order}
{params.rel.estimator}
{params.stat.errorbar}
{params.rel.n_boot}
{params.rel.seed}
orient : "x" or "y"
    Dimension along which the data are sorted / aggregated. Equivalently,
    the "independent variable" of the resulting function.
sort : boolean
    If True, the data will be sorted by the x and y variables, otherwise
    lines will connect points in the order they appear in the dataset.
err_style : "band" or "bars"
    Whether to draw the confidence intervals with translucent error bands
    or discrete error bars.
err_kws : dict of keyword arguments
    Additional parameters to control the aesthetics of the error bars. The
    kwargs are passed either to :meth:`matplotlib.axes.Axes.fill_between`
    or :meth:`matplotlib.axes.Axes.errorbar`, depending on `err_style`.
{params.rel.legend}
{params.rel.ci}
{params.core.ax}
kwargs : key, value mappings
    Other keyword arguments are passed down to
    :meth:`matplotlib.axes.Axes.plot`.

Returns
-------
{returns.ax}

See Also
--------
{seealso.scatterplot}
{seealso.pointplot}

Examples
--------

.. include:: ../docstrings/lineplot.rst

""".format(
    narrative=_relational_narrative,
    params=_param_docs,
    returns=_core_docs["returns"],
    seealso=_core_docs["seealso"],
)


def scatterplot(
    data=None, *,
    x=None, y=None, hue=None, size=None, style=None,
    palette=None, hue_order=None, hue_norm=None,
    sizes=None, size_order=None, size_norm=None,
    markers=True, style_order=None, legend="auto", ax=None,
    **kwargs
):

    p = _ScatterPlotter(
        data=data,
        variables=dict(x=x, y=y, hue=hue, size=size, style=style),
        legend=legend
    )

    p.map_hue(palette=palette, order=hue_order, norm=hue_norm)
    p.map_size(sizes=sizes, order=size_order, norm=size_norm)
    p.map_style(markers=markers, order=style_order)

    if ax is None:
        ax = plt.gca()

    if not p.has_xy_data:
        return ax

    p._attach(ax)

    color = kwargs.pop("color", None)
    kwargs["color"] = _default_color(ax.scatter, hue, color, kwargs)

    p.plot(ax, kwargs)

    return ax


scatterplot.__doc__ = """\
Draw a scatter plot with possibility of several semantic groupings.

{narrative.main_api}

{narrative.relational_semantic}

Parameters
----------
{params.core.data}
{params.core.xy}
hue : vector or key in `data`
    Grouping variable that will produce points with different colors.
    Can be either categorical or numeric, although color mapping will
    behave differently in latter case.
size : vector or key in `data`
    Grouping variable that will produce points with different sizes.
    Can be either categorical or numeric, although size mapping will
    behave differently in latter case.
style : vector or key in `data`
    Grouping variable that will produce points with different markers.
    Can have a numeric dtype but will always be treated as categorical.
{params.core.palette}
{params.core.hue_order}
{params.core.hue_norm}
{params.rel.sizes}
{params.rel.size_order}
{params.rel.size_norm}
{params.rel.markers}
{params.rel.style_order}
{params.rel.legend}
{params.core.ax}
kwargs : key, value mappings
    Other keyword arguments are passed down to
    :meth:`matplotlib.axes.Axes.scatter`.

Returns
-------
{returns.ax}

See Also
--------
{seealso.lineplot}
{seealso.stripplot}
{seealso.swarmplot}

Examples
--------

.. include:: ../docstrings/scatterplot.rst

""".format(
    narrative=_relational_narrative,
    params=_param_docs,
    returns=_core_docs["returns"],
    seealso=_core_docs["seealso"],
)


def _get_plotter_kind(kind):
    """Get Plotter class and plot function for a given relplot kind."""
    if kind == "scatter":
        return _ScatterPlotter, scatterplot, "markers"
    elif kind == "line":
        return _LinePlotter, lineplot, "dashes"
    else:
        err = f"Plot kind {kind} not recognized"
        raise ValueError(err)


def _initialize_plotter(Plotter, kind, data, variables, legend, markers, dashes):
    """Initialize plotter with semantic mappings."""
    if kind == "line":
        dashes = True if dashes is None else dashes
    else:
        markers = True if markers is None else markers

    p = Plotter(data=data, variables=variables, legend=legend)
    return p


def _map_semantics(plotter, palette, hue_order, hue_norm,
                    sizes, size_order, size_norm, markers, dashes, style_order):
    """Map hue, size, and style semantics."""
    plotter.map_hue(palette=palette, order=hue_order, norm=hue_norm)
    plotter.map_size(sizes=sizes, order=size_order, norm=size_norm)
    plotter.map_style(markers=markers, dashes=dashes, order=style_order)


def _extract_semantic_mappings(plotter, kind, markers, dashes):
    """Extract semantic mappings from plotter for use in facet plotting."""
    # Extract hue mapping
    if "hue" in plotter.variables:
        palette = plotter._hue_map.lookup_table
        hue_order = plotter._hue_map.levels
        hue_norm = plotter._hue_map.norm
    else:
        palette = hue_order = hue_norm = None

    # Extract size mapping
    if "size" in plotter.variables:
        sizes = plotter._size_map.lookup_table
        size_order = plotter._size_map.levels
        size_norm = plotter._size_map.norm
    else:
        sizes = size_order = size_norm = None

    # Extract style mapping
    if "style" in plotter.variables:
        style_order = plotter._style_map.levels
        # Check if marker attribute exists in the lookup table (scatter uses markers)
        example_key = next(iter(plotter._style_map.lookup_table.keys()), None)
        has_marker = example_key is not None and "marker" in plotter._style_map.lookup_table.get(example_key, {})
        
        if markers or (kind == "scatter" and has_marker):
            markers = {k: plotter._style_map(k, "marker") for k in style_order}
        else:
            markers = None
        if dashes or (kind == "line" and dashes is not False):
            dashes = {k: plotter._style_map(k, "dashes") for k in style_order}
        else:
            dashes = None
    else:
        markers = dashes = style_order = None

    return dict(
        palette=palette, hue_order=hue_order, hue_norm=hue_norm,
        sizes=sizes, size_order=size_order, size_norm=size_norm,
        markers=markers, dashes=dashes, style_order=style_order,
    )


def _build_plot_kws(semantic_mappings, kwargs, kind):
    """Build keyword arguments for the plot function."""
    plot_kws = semantic_mappings.copy()
    plot_kws["legend"] = False
    plot_kws.update(kwargs)
    if kind == "scatter":
        plot_kws.pop("dashes", None)
    return plot_kws


def _prepare_facet_data(plotter, grid_vars, kind):
    """Prepare data structure for facet plotting."""
    data = grid_vars.pop("data")
    plotter.assign_variables(data, grid_vars)

    # Only keep the actual plot variables (x, y, hue, size, style, units, weight)
    plot_vars = ["x", "y", "hue", "size", "style", "units", "weight"]
    plot_variables = {v: f"_{v}" for v in plotter.variables if v in plot_vars}
    if "weight" in plot_variables:
        plot_variables["weights"] = plot_variables.pop("weight")

    # Handle faceting variable renaming
    facet_vars = ["row", "col"]
    for var in facet_vars:
        if var in plotter.variables and plotter.variables[var] is None:
            plotter.variables[var] = f"_{var}_"
    
    # Only keep non-None values for FacetGrid kwargs
    grid_kws = {}
    for v in facet_vars:
        val = plotter.variables.get(v)
        if val is not None:
            grid_kws[v] = val

    # Build renaming dict: rename all variables with underscore prefix, use original for faceting
    new_cols = {}
    for internal_var in plotter.variables:
        if internal_var in facet_vars:
            # For facet variables, rename to the original column name that FacetGrid expects
            new_cols[internal_var] = plotter.variables[internal_var]
        else:
            new_cols[internal_var] = f"_{internal_var}"
    full_data = plotter.plot_data.rename(columns=new_cols)

    return full_data, grid_kws, plot_variables


def _get_legend_config(kind, kwargs):
    """Get legend configuration parameters."""
    keys = ["c", "color", "alpha", "m", "marker"]
    if kind == "scatter":
        legend_artist = _scatter_legend_artist
        keys += ["s", "facecolor", "fc", "edgecolor", "ec", "linewidth", "lw"]
        size_attr = "s"
    else:
        legend_artist = partial(mpl.lines.Line2D, xdata=[], ydata=[])
        keys += [
            "markersize", "ms",
            "markeredgewidth", "mew",
            "markeredgecolor", "mec",
            "linestyle", "ls",
            "linewidth", "lw",
        ]
        size_attr = "linewidth"

    common_kws = {k: v for k, v in kwargs.items() if k in keys}
    attrs = {"hue": "color", "size": size_attr, "style": None}

    return legend_artist, common_kws, attrs


def _finalize_facet_data(g, plotter, data, x, y):
    """Finalize facet data with original column names."""
    orig_cols = {
        f"_{k}": f"_{k}_" if v is None else v for k, v in plotter.variables.items()
    }
    grid_data = g.data.rename(columns=orig_cols)

    if data is not None and (x is not None or y is not None):
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)
        g.data = pd.merge(
            data,
            grid_data[grid_data.columns.difference(data.columns)],
            left_index=True,
            right_index=True,
        )
    else:
        g.data = grid_data

    return g


def relplot(
    data=None, *,
    x=None, y=None, hue=None, size=None, style=None, units=None, weights=None,
    row=None, col=None, col_wrap=None, row_order=None, col_order=None,
    palette=None, hue_order=None, hue_norm=None,
    sizes=None, size_order=None, size_norm=None,
    markers=None, dashes=None, style_order=None,
    legend="auto", kind="scatter", height=5, aspect=1, facet_kws=None,
    **kwargs
):

    Plotter, func, style_param = _get_plotter_kind(kind)

    # Check for attempt to plot onto specific axes and warn
    if "ax" in kwargs:
        msg = (
            "relplot is a figure-level function and does not accept "
            "the `ax` parameter. You may wish to try {}".format(kind + "plot")
        )
        warnings.warn(msg, UserWarning)
        kwargs.pop("ax")

    # Use the full dataset to map the semantics
    variables = dict(x=x, y=y, hue=hue, size=size, style=style)
    if kind == "line":
        variables["units"] = units
        variables["weight"] = weights
    else:
        if units is not None:
            msg = "The `units` parameter has no effect with kind='scatter'."
            warnings.warn(msg, stacklevel=2)
        if weights is not None:
            msg = "The `weights` parameter has no effect with kind='scatter'."
            warnings.warn(msg, stacklevel=2)

    # Set defaults for markers/dashes based on plot kind
    if kind == "line":
        _dashes = True if dashes is None else dashes
        _markers = markers
    else:
        _markers = True if markers is None else markers
        _dashes = dashes

    p = _initialize_plotter(Plotter, kind, data, variables, legend, _markers, _dashes)
    _map_semantics(p, palette, hue_order, hue_norm, sizes, size_order, size_norm,
                   _markers, _dashes, style_order)

    semantic_mappings = _extract_semantic_mappings(p, kind, _markers, _dashes)
    plot_data = p.plot_data

    plot_kws = _build_plot_kws(semantic_mappings, kwargs, kind)

    # Add the grid semantics onto the plotter
    grid_variables = dict(
        data=data, x=x, y=y, row=row, col=col, hue=hue, size=size, style=style,
    )
    if kind == "line":
        grid_variables.update(units=units, weight=weights)

    full_data, grid_kws, plot_variables = _prepare_facet_data(p, grid_variables, kind)
    plot_kws.update(plot_variables)

    # Set up the FacetGrid object
    facet_kws = {} if facet_kws is None else facet_kws.copy()
    g = FacetGrid(
        data=full_data.dropna(axis=1, how="all"),
        **grid_kws,
        col_wrap=col_wrap, row_order=row_order, col_order=col_order,
        height=height, aspect=aspect, dropna=False,
        **facet_kws
    )

    # Draw the plot
    g.map_dataframe(func, **plot_kws)

    # Label the axes, using the original variables
    g.set_axis_labels(p.variables.get("x") or "", p.variables.get("y") or "")

    if legend:
        p.plot_data = plot_data
        legend_artist, common_kws, attrs = _get_legend_config(kind, kwargs)
        p.add_legend_data(g.axes.flat[0], legend_artist, common_kws, attrs)
        if p.legend_data:
            g.add_legend(legend_data=p.legend_data,
                         label_order=p.legend_order,
                         title=p.legend_title,
                         adjust_subtitles=True)

    g = _finalize_facet_data(g, p, data, x, y)

    return g


relplot.__doc__ = """\
Figure-level interface for drawing relational plots onto a FacetGrid.

This function provides access to several different axes-level functions
that show the relationship between two variables with semantic mappings
of subsets. The `kind` parameter selects the underlying axes-level
function to use:

- :func:`scatterplot` (with `kind="scatter"`; the default)
- :func:`lineplot` (with `kind="line"`)

Extra keyword arguments are passed to the underlying function, so you
should refer to the documentation for each to see kind-specific options.

{narrative.main_api}

{narrative.relational_semantic}

After plotting, the :class:`FacetGrid` with the plot is returned and can
be used directly to tweak supporting plot details or add other layers.

Parameters
----------
{params.core.data}
{params.core.xy}
hue : vector or key in `data`
    Grouping variable that will produce elements with different colors.
    Can be either categorical or numeric, although color mapping will
    behave differently in latter case.
size : vector or key in `data`
    Grouping variable that will produce elements with different sizes.
    Can be either categorical or numeric, although size mapping will
    behave differently in latter case.
style : vector or key in `data`
    Grouping variable that will produce elements with different styles.
    Can have a numeric dtype but will always be treated as categorical.
{params.rel.units}
weights : vector or key in `data`
    Data values or column used to compute weighted estimation.
    Note that use of weights currently limits the choice of statistics
    to a 'mean' estimator and 'ci' errorbar.
{params.facets.rowcol}
{params.facets.col_wrap}
row_order, col_order : lists of strings
    Order to organize the rows and/or columns of the grid in, otherwise the
    orders are inferred from the data objects.
{params.core.palette}
{params.core.hue_order}
{params.core.hue_norm}
{params.rel.sizes}
{params.rel.size_order}
{params.rel.size_norm}
{params.rel.style_order}
{params.rel.dashes}
{params.rel.markers}
{params.rel.legend}
kind : string
    Kind of plot to draw, corresponding to a seaborn relational plot.
    Options are `"scatter"` or `"line"`.
{params.facets.height}
{params.facets.aspect}
facet_kws : dict
    Dictionary of other keyword arguments to pass to :class:`FacetGrid`.
kwargs : key, value pairings
    Other keyword arguments are passed through to the underlying plotting
    function.

Returns
-------
{returns.facetgrid}

Examples
--------

.. include:: ../docstrings/relplot.rst

""".format(
    narrative=_relational_narrative,
    params=_param_docs,
    returns=_core_docs["returns"],
)
