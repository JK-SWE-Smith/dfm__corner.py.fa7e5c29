# -*- coding: utf-8 -*-

__all__ = [
    "corner_impl",
    "hist2d",
    "quantile",
    "overplot_lines",
    "overplot_points",
]

import copy
import logging

import matplotlib
import numpy as np
from matplotlib import pyplot as pl
from matplotlib.colors import LinearSegmentedColormap, colorConverter
from matplotlib.ticker import (
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullLocator,
    ScalarFormatter,
)

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    gaussian_filter = None


def corner_impl(xs, bins=20, range=None, axes_scale='linear', weights=None,
    color=None, hist_bin_factor=1, smooth=None, smooth1d=None, labels=None,
    label_kwargs=None, titles=None, show_titles=False, title_fmt='.2f',
    title_kwargs=None, truths=None, truth_color='#4682b4', scale_hist=False,
    quantiles=None, title_quantiles=None, verbose=False, fig=None,
    max_n_ticks=5, top_ticks=False, use_math_text=False, reverse=False,
    labelpad=0.0, hist_kwargs=None, **hist2d_kwargs):
    """Generate a corner plot showing 1D and 2D marginal distributions."""
    
    # Parse input data
    xs = _parse_input(xs)
    K = len(xs)
    
    if quantiles is None:
        quantiles = []
    
    if title_quantiles is None:
        title_quantiles = [0.5]
    
    # Determine the figure and axes
    if fig is None:
        fig, axes = pl.subplots(K, K)
    else:
        axes, _ = _get_fig_axes(fig, K)
    
    # Set up default values
    if color is None:
        color = matplotlib.rcParams["lines.color"]
    
    if hist_kwargs is None:
        hist_kwargs = {}
    
    if label_kwargs is None:
        label_kwargs = {}
    
    if title_kwargs is None:
        title_kwargs = {}
    
    # Convert axes_scale to a list if it's a string
    if isinstance(axes_scale, str):
        axes_scale = [axes_scale] * K
    
    # Determine the range if not provided
    if range is None:
        range = []
        for i in range(K):
            if weights is None:
                min_val = np.min(xs[i])
                max_val = np.max(xs[i])
            else:
                min_val = np.min(xs[i])
                max_val = np.max(xs[i])
            
            # Add a small buffer to the range
            delta = (max_val - min_val) / 100
            range.append([min_val - delta, max_val + delta])
    
    # Process each subplot
    for i in range(K):
        for j in range(K):
            ax = axes[i, j]
            
            if j > i:
                # Upper triangle - hide the axes
                ax.set_frame_on(False)
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            
            # Get the range for this pair
            if range is not None:
                if len(range) == K:
                    x_range = range[i]
                    y_range = range[j] if j != i else range[i]
                else:
                    x_range = range[0]
                    y_range = range[1] if len(range) > 1 else range[0]
            else:
                x_range = None
                y_range = None
            
            if i == j:
                # Diagonal - 1D histogram
                x = xs[i]
                
                # Determine bins for 1D histogram
                n_bins = int(bins * hist_bin_factor)
                
                # Compute histogram
                if weights is None:
                    hist, bin_edges = np.histogram(x, bins=n_bins, range=x_range)
                else:
                    hist, bin_edges = np.histogram(x, bins=n_bins, range=x_range, weights=weights)
                
                # Normalize if scale_hist is True
                if scale_hist:
                    hist = hist.astype(float) / hist.sum()
                
                # Compute bin centers
                bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                
                # Apply smoothing if requested
                if smooth1d is not None:
                    if gaussian_filter is None:
                        raise ImportError("Please install scipy for smoothing")
                    hist = gaussian_filter(hist, smooth1d)
                
                # Plot the histogram
                if hist_kwargs.get('type', 'bar') == 'bar':
                    ax.bar(bin_centers, hist, width=0.9 * (bin_edges[1] - bin_edges[0]),
                           color=color, alpha=0.6, **hist_kwargs)
                else:
                    ax.plot(bin_centers, hist, color=color, **hist_kwargs)
                
                # Set limits
                ax.set_xlim(x_range)
                if scale_hist:
                    ax.set_ylim(0, hist.max() * 1.1)
                
                # Add truth line if provided
                if truths is not None and truths[i] is not None:
                    ax.axvline(truths[i], color=truth_color, linestyle='--', linewidth=1)
                
                # Add title if requested
                if show_titles:
                    title = ""
                    if titles is not None and titles[i] is not None:
                        title = titles[i]
                    else:
                        # Compute quantiles for the title
                        for q in title_quantiles:
                            q_val = quantile(x, [q], weights=weights)[0]
                            title += "{0}={1:{2}} ".format(
                                "" if len(title_quantiles) == 1 else "50%",
                                q_val, title_fmt
                            )
                    ax.set_title(title, **title_kwargs)
                
                # Set x-axis scale
                if axes_scale[i] == 'log':
                    ax.set_xscale('log')
                
                # Configure ticks
                if top_ticks:
                    ax.xaxis.tick_top()
                ax.xaxis.set_major_locator(MaxNLocator(max_n_ticks, integer=True))
                if use_math_text:
                    ax.xaxis.set_major_formatter(FormatStrFormatter('$\mathdefault{%g}$'))
                
            else:
                # Lower triangle - 2D histogram (hist2d)
                x = xs[j]
                y = xs[i]
                
                # Determine the range for hist2d
                hist2d_range = [x_range, y_range]
                
                # Call hist2d
                hist2d(
                    x, y,
                    bins=bins,
                    range=hist2d_range,
                    axes_scale=[axes_scale[j], axes_scale[i]],
                    weights=weights,
                    color=color,
                    smooth=smooth,
                    ax=ax,
                    **hist2d_kwargs,
                )
                
                # Add truth lines if provided
                if truths is not None:
                    if truths[j] is not None:
                        ax.axvline(truths[j], color=truth_color, linestyle='--', linewidth=1)
                    if truths[i] is not None:
                        ax.axhline(truths[i], color=truth_color, linestyle='--', linewidth=1)
    
    # Set up labels on the edges
    for i in range(K):
        # y-axis labels on the left
        if labels is not None:
            if reverse:
                ax = axes[i, 0]
            else:
                ax = axes[i, 0]
            ax.set_ylabel(labels[i], labelpad=labelpad, **label_kwargs)
        
        # x-axis labels on the bottom
        if labels is not None:
            if reverse:
                ax = axes[K - 1, K - 1 - i]
            else:
                ax = axes[K - 1, i]
            ax.set_xlabel(labels[i], labelpad=labelpad, **label_kwargs)
    
    # Handle reverse
    if reverse:
        fig.clear()
        axes = fig.subplots(K, K)
        
        for i in range(K):
            for j in range(K):
                src_i = K - 1 - i
                src_j = K - 1 - j
                
                if j > i:
                    axes[i, j].set_frame_on(False)
                    axes[i, j].set_xticks([])
                    axes[i, j].set_yticks([])
                    continue
                
                # Copy the plot from the source position
                src_ax = axes[src_i, src_j]
                dst_ax = axes[i, j]
                
                # Get all children from source and add to destination
                for child in src_ax.get_children():
                    if child not in dst_ax.get_children():
                        dst_ax.add_artist(child)
                
                # Copy axis properties
                dst_ax.set_xlim(src_ax.get_xlim())
                dst_ax.set_ylim(src_ax.get_ylim())
                dst_ax.set_xscale(src_ax.get_xscale())
                dst_ax.set_yscale(src_ax.get_yscale())
    
    if verbose:
        print("Corner plot generated with {} dimensions".format(K))
    
    return fig, axes


def quantile(x, q, weights=None):
    """
    Compute sample quantiles with support for weighted samples.

    Note
    ----
    When ``weights`` is ``None``, this method simply calls numpy's percentile
    function with the values of ``q`` multiplied by 100.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    q : array_like[nquantiles,]
       The list of quantiles to compute. These should all be in the range
       ``[0, 1]``.

    weights : Optional[array_like[nsamples,]]
        An optional weight corresponding to each sample. These

    Returns
    -------
    quantiles : array_like[nquantiles,]
        The sample quantiles computed at ``q``.

    Raises
    ------
    ValueError
        For invalid quantiles; ``q`` not in ``[0, 1]`` or dimension mismatch
        between ``x`` and ``weights``.

    """
    x = np.atleast_1d(x)
    q = np.atleast_1d(q)

    if np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError("Quantiles must be between 0 and 1")

    if weights is None:
        return np.percentile(x, list(100.0 * q))
    else:
        weights = np.atleast_1d(weights)
        if len(x) != len(weights):
            raise ValueError("Dimension mismatch: len(weights) != len(x)")
        idx = np.argsort(x)
        sw = weights[idx]
        cdf = np.cumsum(sw)[:-1]
        cdf /= cdf[-1]
        cdf = np.append(0, cdf)
        return np.interp(q, cdf, x[idx]).tolist()


def hist2d(
    x,
    y,
    bins=20,
    range=None,
    axes_scale=["linear", "linear"],
    weights=None,
    levels=None,
    smooth=None,
    ax=None,
    color=None,
    quiet=False,
    plot_datapoints=True,
    plot_density=True,
    plot_contours=True,
    no_fill_contours=False,
    fill_contours=False,
    contour_kwargs=None,
    contourf_kwargs=None,
    data_kwargs=None,
    pcolor_kwargs=None,
    new_fig=True,
    force_range=False,
    **kwargs,
):
    """
    Plot a 2-D histogram of samples.

    Parameters
    ----------
    x : array_like[nsamples,]
       The samples.

    y : array_like[nsamples,]
       The samples.

    axes_scale : iterable (2,)
        Scale (``"linear"``, ``"log"``) to use for each dimension.

    quiet : bool
        If true, suppress warnings for small datasets.

    levels : array_like
        Confidence levels to use to draw contours.
        If None, confidence levels (0.118, 0.393, 0.675, and 0.864) will be drawn.
        For a 2D Gaussian distribution, these correspond to contours separated from the
        center of the distribution by (0.5, 1, 1.5, 2)-sigma.
        See https://corner.readthedocs.io/en/latest/pages/sigmas/

    ax : matplotlib.Axes
        A axes instance on which to add the 2-D histogram.

    plot_datapoints : bool
        Draw the individual data points.

    plot_density : bool
        Draw the density colormap.

    plot_contours : bool
        Draw the contours.

    no_fill_contours : bool
        Add no filling at all to the contours (unlike setting
        ``fill_contours=False``, which still adds a white fill at the densest
        points).

    fill_contours : bool
        Fill the contours.

    contour_kwargs : dict
        Any additional keyword arguments to pass to the `contour` method.

    contourf_kwargs : dict
        Any additional keyword arguments to pass to the `contourf` method.

    data_kwargs : dict
        Any additional keyword arguments to pass to the `plot` method when
        adding the individual data points.

    pcolor_kwargs : dict
        Any additional keyword arguments to pass to the `pcolor` method when
        adding the density colormap.

    """
    if ax is None:
        ax = pl.gca()

    # Set the default range based on the data range if not provided.
    if range is None:
        if "extent" in kwargs:
            logging.warning(
                "Deprecated keyword argument 'extent'. Use 'range' instead."
            )
            range = kwargs["extent"]
        else:
            range = [[x.min(), x.max()], [y.min(), y.max()]]

    # Set up the default plotting arguments.
    if color is None:
        color = matplotlib.rcParams["ytick.color"]

    # Choose the default "sigma" contour levels.
    if levels is None:
        levels = 1.0 - np.exp(-0.5 * np.arange(0.5, 2.1, 0.5) ** 2)

    # This is the base color of the axis (background color)
    base_color = ax.get_facecolor()

    # This is the color map for the density plot, over-plotted to indicate the
    # density of the points near the center.
    density_cmap = LinearSegmentedColormap.from_list(
        "density_cmap", [color, colorConverter.to_rgba(base_color, alpha=0.0)]
    )

    # This color map is used to hide the points at the high density areas.
    base_cmap = LinearSegmentedColormap.from_list(
        "base_cmap", [base_color, base_color], N=2
    )

    # This "color map" is the list of colors for the contour levels if the
    # contours are filled.
    rgba_color = colorConverter.to_rgba(color)
    contour_cmap = [list(rgba_color) for l in levels] + [rgba_color]
    for i, l in enumerate(levels):
        contour_cmap[i][-1] *= float(i) / (len(levels) + 1)

    # Parse the bin specifications.
    try:
        bins = [int(bins) for _ in range]
    except TypeError:
        if len(bins) != len(range):
            raise ValueError("Dimension mismatch between bins and range")

    # We'll make the 2D histogram to directly estimate the density.
    bins_2d = []
    if axes_scale[0] == "linear":
        bins_2d.append(np.linspace(min(range[0]), max(range[0]), bins[0] + 1))
    elif axes_scale[0] == "log":
        bins_2d.append(
            np.logspace(
                np.log10(min(range[0])),
                np.log10(max(range[0])),
                bins[0] + 1,
            )
        )

    if axes_scale[1] == "linear":
        bins_2d.append(np.linspace(min(range[1]), max(range[1]), bins[1] + 1))
    elif axes_scale[1] == "log":
        bins_2d.append(
            np.logspace(
                np.log10(min(range[1])),
                np.log10(max(range[1])),
                bins[1] + 1,
            )
        )

    try:
        H, X, Y = np.histogram2d(
            x.flatten(),
            y.flatten(),
            bins=bins_2d,
            weights=weights,
        )
    except ValueError:
        raise ValueError(
            "It looks like at least one of your sample columns "
            "have no dynamic range. You could try using the "
            "'range' argument."
        )
    if H.sum() == 0:
        raise ValueError(
            "It looks like the provided 'range' is not valid "
            "or the sample is empty."
        )

    if smooth is not None:
        if gaussian_filter is None:
            raise ImportError("Please install scipy for smoothing")
        H = gaussian_filter(H, smooth)

    if plot_contours or plot_density:
        # Compute the density levels.
        Hflat = H.flatten()
        inds = np.argsort(Hflat)[::-1]
        Hflat = Hflat[inds]
        sm = np.cumsum(Hflat)
        sm /= sm[-1]
        V = np.empty(len(levels))
        for i, v0 in enumerate(levels):
            try:
                V[i] = Hflat[sm <= v0][-1]
            except IndexError:
                V[i] = Hflat[0]
        V.sort()
        m = np.diff(V) == 0
        if np.any(m) and not quiet:
            logging.warning("Too few points to create valid contours")
        while np.any(m):
            V[np.where(m)[0][0]] *= 1.0 - 1e-4
            m = np.diff(V) == 0
        V.sort()

        # Compute the bin centers.
        X1, Y1 = 0.5 * (X[1:] + X[:-1]), 0.5 * (Y[1:] + Y[:-1])

        # Extend the array for the sake of the contours at the plot edges.
        H2 = H.min() + np.zeros((H.shape[0] + 4, H.shape[1] + 4))
        H2[2:-2, 2:-2] = H
        H2[2:-2, 1] = H[:, 0]
        H2[2:-2, -2] = H[:, -1]
        H2[1, 2:-2] = H[0]
        H2[-2, 2:-2] = H[-1]
        H2[1, 1] = H[0, 0]
        H2[1, -2] = H[0, -1]
        H2[-2, 1] = H[-1, 0]
        H2[-2, -2] = H[-1, -1]
        X2 = np.concatenate(
            [
                X1[0] + np.array([-2, -1]) * np.diff(X1[:2]),
                X1,
                X1[-1] + np.array([1, 2]) * np.diff(X1[-2:]),
            ]
        )
        Y2 = np.concatenate(
            [
                Y1[0] + np.array([-2, -1]) * np.diff(Y1[:2]),
                Y1,
                Y1[-1] + np.array([1, 2]) * np.diff(Y1[-2:]),
            ]
        )

    if plot_datapoints:
        if data_kwargs is None:
            data_kwargs = dict()
        data_kwargs["color"] = data_kwargs.get("color", color)
        data_kwargs["ms"] = data_kwargs.get("ms", 2.0)
        data_kwargs["mec"] = data_kwargs.get("mec", "none")
        data_kwargs["alpha"] = data_kwargs.get("alpha", 0.1)
        ax.plot(x, y, "o", zorder=-1, rasterized=True, **data_kwargs)

    # Plot the base fill to hide the densest data points.
    if (plot_contours or plot_density) and not no_fill_contours:
        ax.contourf(
            X2,
            Y2,
            H2.T,
            [V.min(), H.max()],
            cmap=base_cmap,
            antialiased=False,
        )

    if plot_contours and fill_contours:
        if contourf_kwargs is None:
            contourf_kwargs = dict()
        contourf_kwargs["colors"] = contourf_kwargs.get("colors", contour_cmap)
        contourf_kwargs["antialiased"] = contourf_kwargs.get(
            "antialiased", False
        )
        ax.contourf(
            X2,
            Y2,
            H2.T,
            np.concatenate([[0], V, [H.max() * (1 + 1e-4)]]),
            **contourf_kwargs,
        )

    # Plot the density map. This can't be plotted at the same time as the
    # contour fills.
    elif plot_density:
        if pcolor_kwargs is None:
            pcolor_kwargs = dict()
        ax.pcolor(X, Y, H.max() - H.T, cmap=density_cmap, **pcolor_kwargs)

    # Plot the contour edge colors.
    if plot_contours:
        if contour_kwargs is None:
            contour_kwargs = dict()
        contour_kwargs["colors"] = contour_kwargs.get("colors", color)
        ax.contour(X2, Y2, H2.T, V, **contour_kwargs)

    _set_xlim(force_range, new_fig, ax, range[0])
    _set_ylim(force_range, new_fig, ax, range[1])
    ax.set_xscale(axes_scale[0])
    ax.set_yscale(axes_scale[1])


def overplot_lines(fig, xs, reverse=False, **kwargs):
    """
    Overplot lines on a figure generated by ``corner.corner``

    Parameters
    ----------
    fig : Figure
        The figure generated by a call to :func:`corner.corner`.

    xs : array_like[ndim]
       The values where the lines should be plotted. This must have ``ndim``
       entries, where ``ndim`` is compatible with the :func:`corner.corner`
       call that originally generated the figure. The entries can optionally
       be ``None`` to omit the line in that axis.

    reverse: bool
       A boolean flag that should be set to 'True' if the corner plot itself
       was plotted with 'reverse=True'.

    **kwargs
        Any remaining keyword arguments are passed to the ``ax.axvline``
        method.

    """
    K = len(xs)
    axes, _ = _get_fig_axes(fig, K)
    if reverse:
        for k1 in range(K):
            if xs[k1] is not None:
                axes[K - k1 - 1, K - k1 - 1].axvline(xs[k1], **kwargs)
            for k2 in range(k1 + 1, K):
                if xs[k1] is not None:
                    axes[K - k2 - 1, K - k1 - 1].axvline(xs[k1], **kwargs)
                if xs[k2] is not None:
                    axes[K - k2 - 1, K - k1 - 1].axhline(xs[k2], **kwargs)

    else:
        for k1 in range(K):
            if xs[k1] is not None:
                axes[k1, k1].axvline(xs[k1], **kwargs)
            for k2 in range(k1 + 1, K):
                if xs[k1] is not None:
                    axes[k2, k1].axvline(xs[k1], **kwargs)
                if xs[k2] is not None:
                    axes[k2, k1].axhline(xs[k2], **kwargs)


def overplot_points(fig, xs, reverse=False, **kwargs):
    """
    Overplot points on a figure generated by ``corner.corner``

    Parameters
    ----------
    fig : Figure
        The figure generated by a call to :func:`corner.corner`.

    xs : array_like[nsamples, ndim]
       The coordinates of the points to be plotted. This must have an ``ndim``
       that is compatible with the :func:`corner.corner` call that originally
       generated the figure.

    reverse: bool
       A boolean flag that should be set to 'True' if the corner plot itself
       was plotted with 'reverse=True'.

    **kwargs
        Any remaining keyword arguments are passed to the ``ax.plot``
        method.

    """
    kwargs["marker"] = kwargs.pop("marker", ".")
    kwargs["linestyle"] = kwargs.pop("linestyle", "none")
    xs = _parse_input(xs)
    K = len(xs)
    axes, _ = _get_fig_axes(fig, K)
    if reverse:
        for k1 in range(K):
            for k2 in range(k1):
                axes[K - k1 - 1, K - k2 - 1].plot(xs[k2], xs[k1], **kwargs)

    else:
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                axes[k2, k1].plot(xs[k1], xs[k2], **kwargs)


def axis_from_param_indices(fig, ix, iy, return_axis=True):
    """
    Get axis corresponding to indices ``ix``, ``iy`` of the input data.  This can be used, e.g., for
    manually adding additional data or labels to a specific axis.  This is the inverse of
    `param_indices_from_axis`.

    Parameters
    ----------
    fig : Figure
        The figure generated by a call to :func:`corner.corner`.

    ix, iy : int
        Indices of the parameter list corresponding to the plotted ``x`` and ``y`` axes.  Only cases
        where ``ix <= iy`` have plotted axes, and ``ix == iy`` corresponds to the histogram axis for
        parameter index ``ix``.  The function doesn't raise an error when ``ix > iy`` corresponding to one
        of the hidden axes, though it does raise an error if either ``ix`` or ``iy`` is too large for the
        dimensions of the plotted ``fig``.

    return_axis : bool
        Return either the axis itself or its integer index

    Returns
    -------
    ax : axis
        Entry in the ``fig.axes`` list.
    """
    ndim = int(np.sqrt(len(fig.axes)))
    if ix > ndim - 1:
        msg = f"ix={ix} too large for ndim={ndim}"
        raise ValueError(msg)
    elif iy > ndim - 1:
        msg = f"ix={ix} too large for ndim={ndim}"
        raise ValueError(msg)

    for i in range(ndim**2):
        ix_i = range(ndim)[(i % ndim)]
        iy_i = range(ndim)[(i // ndim) - ndim]

        if (ix == ix_i) & (iy == iy_i):
            break

    if return_axis:
        return fig.axes[i]
    else:
        return i


def param_indices_from_axis(fig, i):
    """
    Get indices ``ix``, ``iy`` of the input data associated with one of the plotted axes.  This is the
    inverse of `axis_from_param_indices`.

    Parameters
    ----------
    fig : Figure
        The figure generated by a call to :func:`corner.corner`.

    i : int
        Index of an entry in the ``fig.axes`` list

    Returns
    -------
    ix, iy : int
        Indices of the figure axes list corresponding to the plotted ``x`` and ``y`` of the specified axis
        index
    """
    if i > len(fig.axes):
        msg = f"{i} must be < len(fig.axes) = {len(fig.axes)}"
        raise ValueError(msg)

    ndim = int(np.sqrt(len(fig.axes)))

    ix = range(ndim)[(i % ndim)]
    iy = range(ndim)[(i // ndim) - ndim]

    return ix, iy


def _parse_input(xs):
    xs = np.atleast_1d(xs)
    if len(xs.shape) == 1:
        xs = np.atleast_2d(xs)
    else:
        assert len(xs.shape) == 2, "The input sample array must be 1- or 2-D."
        xs = xs.T
    return xs


def _get_fig_axes(fig, K):
    if not fig.axes:
        return fig.subplots(K, K), True
    try:
        axarr = np.array(fig.axes).reshape((K, K))
        return axarr.item() if axarr.size == 1 else axarr.squeeze(), False
    except ValueError:
        raise ValueError(
            (
                "Provided figure has {0} axes, but data has "
                "dimensions K={1}"
            ).format(len(fig.axes), K)
        )


def _set_xlim(force, new_fig, ax, new_xlim):
    if force or new_fig:
        return ax.set_xlim(new_xlim)
    xlim = ax.get_xlim()
    return ax.set_xlim([min(xlim[0], new_xlim[0]), max(xlim[1], new_xlim[1])])


def _set_ylim(force, new_fig, ax, new_ylim):
    if force or new_fig:
        return ax.set_ylim(new_ylim)
    ylim = ax.get_ylim()
    return ax.set_ylim([min(ylim[0], new_ylim[0]), max(ylim[1], new_ylim[1])])
