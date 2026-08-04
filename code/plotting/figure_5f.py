"""
Figure 5F: schematic of the overlap between the visual and spontaneous subspaces.

Each subspace is drawn as a plane in the space of population activity.  The two
planes share a single direction — the dashed diagonal — which is the picture the
overlap spectrum in Figure 5G-H puts numbers on: the shared variance is carried
almost entirely by one dimension.

This panel is a drawing and reads no data.

Usage
-----
    python -m plotting.figure_5f
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


SUBSPACE_COLORS = {'stimulus': 'purple', 'spontaneous': 'orange'}

LABEL_SIZE = 11


def parallelogram(x_start, y_start, width, height, slant, slant_axis):
    """A parallelogram as a list of (x, y) vertices.

    Starts as the rectangle anchored at (``x_start``, ``y_start``); ``slant``
    then displaces the far edge along ``slant_axis``, which tips the plane over
    towards the diagonal.
    """
    x = np.array([x_start,
                  x_start + width,
                  x_start + width,
                  x_start])
    y = np.array([y_start,
                  y_start,
                  y_start + height,
                  y_start + height])

    if slant_axis == 'x':
        # the top edge slides right
        x = x + np.array([0, 0, slant, slant])
    elif slant_axis == 'y':
        # the right edge slides up
        y = y + np.array([0, slant, slant, 0])
    else:
        raise ValueError("slant_axis must be 'x' or 'y', got %r" % slant_axis)

    return list(zip(x, y))


def plot_figure(save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        # The two axes of the (schematic) activity space
        ax.plot([0, 0], [0, 1], color='black')
        ax.plot([0, 1], [0, 0], color='black')

        # The direction the two subspaces have in common
        diag_vals = np.linspace(0, 1, 100)
        ax.plot(diag_vals, diag_vals, color='gray', linestyle='--')

        # Stimulus subspace: wide, slanted over in x
        x_start, y_start, width, height, slant = 0.1, 0.05, 0.6, 0.3, 0.3
        ax.add_patch(mpl.patches.Polygon(
            xy=parallelogram(x_start, y_start, width, height, slant, 'x'),
            fill=True, color=SUBSPACE_COLORS['stimulus'], alpha=0.5, lw=0))
        ax.text((x_start + width + slant) / 2 + 0.1,
                (y_start + height) / 2 + 0.05,
                'Stimulus subspace', color=SUBSPACE_COLORS['stimulus'],
                ha='center', va='center', size=LABEL_SIZE)

        # Spontaneous subspace: tall, slanted over in y
        x_start, y_start, width, height, slant = 0.05, 0.1, 0.3, 0.6, 0.3
        ax.add_patch(mpl.patches.Polygon(
            xy=parallelogram(x_start, y_start, width, height, slant, 'y'),
            fill=True, color=SUBSPACE_COLORS['spontaneous'], alpha=0.5, lw=0))
        ax.text((x_start + width + slant) / 2 - 0.1,
                (y_start + height) / 2 + 0.2,
                'Spontaneous \n subspace', color=SUBSPACE_COLORS['spontaneous'],
                ha='center', va='center', size=LABEL_SIZE, rotation=45)

        ax.text(0.45, 0.5, 'One dimension overlap', size=LABEL_SIZE,
                color='gray', rotation=45)

        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

    if save:
        config.save_fig(fig, name='figure_5f_subspace_overlap_schematic',
                        subfolder='figure_5')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
