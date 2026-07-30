"""
Plotting helpers shared across figure scripts.

``plot_boxplot`` is carried over from ``src/visualization/vizstat.py`` in the
multisensory-integration repository, trimmed to the options actually used by
the figures in this paper.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_boxplot(df, group_cond_name, variable_name, box_colors,
                 group_name_order=None, vert_boxplot=True, show_outlier=False,
                 custom_cond_pos=None, fig=None, ax=None, verbose=False):
    """
    Boxplot of one variable split by a grouping column, with all whisker / cap /
    box elements sharing a colour and a white median line.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per sample (usually one row per recording session).
    group_cond_name : str
        Column holding the grouping variable (usually ``'mouseType'``).
    variable_name : str
        Column holding the values to plot.
    box_colors : list of str
        One colour per group, in the order given by ``group_name_order``.
    group_name_order : list of str, optional
        Order in which groups are placed along the category axis.
    vert_boxplot : bool
        If True the boxes run vertically (values on the y-axis).
    show_outlier : bool
        Whether to draw flier points.
    custom_cond_pos : list of float, optional
        Explicit positions for each group on the category axis.

    Returns
    -------
    fig, ax
    """
    if fig is None and ax is None:
        fig, ax = plt.subplots()
        fig.set_size_inches(6, 4)

    if group_name_order is None:
        group_name_order = np.unique(df[group_cond_name])

    for n_group, group_cond in enumerate(group_name_order):

        if verbose:
            print('Group: ', group_cond)

        group_subset_df = df.loc[df[group_cond_name] == group_cond]

        if len(group_subset_df) == 0:
            print('Warning: no rows for group %s' % group_cond)
            continue

        if custom_cond_pos is not None:
            x_pos = custom_cond_pos[n_group]
        else:
            x_pos = n_group

        cond_boxplot = ax.boxplot(
            group_subset_df[variable_name],
            positions=[x_pos],
            patch_artist=True,
            showfliers=show_outlier,
            vert=vert_boxplot,
        )

        color = box_colors[n_group]
        for item in ['boxes', 'whiskers', 'fliers', 'caps']:
            plt.setp(cond_boxplot[item], color=color)
        plt.setp(cond_boxplot['medians'], color='white')

    return fig, ax


def p_val_to_stars(p_val):
    """Convert a p-value to the significance annotation used in the figures."""
    if p_val < 0.001:
        return '***'
    elif p_val < 0.01:
        return '**'
    elif p_val < 0.05:
        return '*'
    return 'ns'


def add_significance_bracket(ax, p_val, bracket_pos, group_pos=(0, 1),
                             tick_length=0.01, text_offset=0.01,
                             orientation='vertical', color='black', lw=1):
    """
    Draw the square significance bracket joining two boxes, annotated with stars.

    Parameters
    ----------
    ax : matplotlib axis
    p_val : float
        p-value used to pick the annotation text.
    bracket_pos : float
        Position of the bracket along the *value* axis (y if vertical).
    group_pos : tuple of float
        Positions of the two groups along the *category* axis.
    tick_length : float
        Length of the downward ticks at each end of the bracket.
    text_offset : float
        Offset of the star text beyond the bracket.
    orientation : {'vertical', 'horizontal'}
        Matches the orientation of the boxplot.
    """
    stars = p_val_to_stars(p_val)
    g0, g1 = group_pos

    if orientation == 'vertical':
        ax.plot([g0, g1], [bracket_pos, bracket_pos], color=color, lw=lw)
        ax.plot([g0, g0], [bracket_pos - tick_length, bracket_pos], color=color, lw=lw)
        ax.plot([g1, g1], [bracket_pos - tick_length, bracket_pos], color=color, lw=lw)
        ax.text((g0 + g1) / 2, bracket_pos + text_offset, stars,
                color=color, rotation=0, va='center', ha='center')
    else:
        ax.plot([bracket_pos, bracket_pos], [g0, g1], color=color, lw=lw)
        ax.plot([bracket_pos - tick_length, bracket_pos], [g0, g0], color=color, lw=lw)
        ax.plot([bracket_pos - tick_length, bracket_pos], [g1, g1], color=color, lw=lw)
        ax.text(bracket_pos + text_offset, (g0 + g1) / 2, stars,
                color=color, rotation=-90, va='center')

    return ax


def scatter_individual_points(ax, values_per_group, colors, group_pos=(0, 1),
                              orientation='vertical', dot_size=8, lw=1):
    """Overlay one dot per session on top of the boxes."""
    for values, color, pos in zip(values_per_group, colors, group_pos):
        if orientation == 'vertical':
            ax.scatter(np.repeat(pos, len(values)), values, s=dot_size, lw=lw,
                       color=color, edgecolor='black', zorder=10)
        else:
            ax.scatter(values, np.repeat(pos, len(values)), s=dot_size, lw=lw,
                       color=color, edgecolor='black', zorder=10)
    return ax
