"""
Figure 5G-H insets: distribution of weights on the first shared dimension.

Each neuron has a weight on the first dimension of the subspace shared between
spontaneous and visual activity.  The weights are almost all of one sign, which
is what makes the overlap one-dimensional rather than a contrast between two
groups of cells.  One faint curve per session, with the mean over sessions drawn
on top, separately for stationary and movement periods.

Weights are scaled by the square root of the session's cell count before
histogramming.  A singular vector has unit norm, so its typical entry shrinks as
1/sqrt(N); multiplying it back up puts sessions of different sizes on the same
axis, and is what stops the two layers -- which differ in how many cells they
contribute -- being pushed apart by cell count alone.

Inputs
------
SVC_stim_response_overlap/sum-to-one/sqrt-normalized/*.npz
    Per-session weights of every cell on the first shared dimension, separately
    for movement (``overlap_dimension_1_movement``) and stationary
    (``overlap_dimension_1_non_movement``) periods.

    Note the folder.  The parent `SVC_stim_response_overlap` holds an earlier
    run whose `movement_SVC1_weights` and `non_movement_SVC1_weights` arrays
    look like the same quantity but are a different vintage; this panel is drawn
    from the `sum-to-one/sqrt-normalized` run of 2025-06-23, which is the day the
    published figure was saved.  The two disagree by about a quarter on L5.

    The covariance csvs beside these files differ from the parent folder's only
    in the absolute `covariance` and `pre_PCA_covariance` columns; every
    fraction column is identical, so panels 5G, 5H and 5I, which read fractions,
    are unaffected by the distinction.

Reproduces the published inset exactly.  Peak densities, against the values read
off ``SVC_cvPC_and_weights_v5_2025-06-23.svg`` in the paper folder:

    peak density        L2/3     L5
    stationary          1.492    1.245
    movement            1.268    0.942

Usage
-----
    python -m plotting.figure_5gh_inset
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


WEIGHTS_FOLDER = config.data_path(
    'SVC_stim_response_overlap', 'sum-to-one', 'sqrt-normalized')

WEIGHT_BINS = np.linspace(-1, 3, 100)

# Behavioural state as stored, and the panel it belongs to
STATES = [
    ('overlap_dimension_1_non_movement', 'Stationary', 'G'),
    ('overlap_dimension_1_movement', 'Movement', 'H'),
]

# L5 drawn last, as in the panels it sits inside
DRAW_ORDER = ['camkii', 'rbp4']


def load_weights():
    """Per-session weight distributions, scaled by the square root of N."""
    paths = sorted(glob.glob(os.path.join(WEIGHTS_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No npz files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (WEIGHTS_FOLDER, config.DATA_ROOT))

    densities = {key: {genotype: [] for genotype in DRAW_ORDER}
                 for key, _, _ in STATES}
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            genotype = str(data['genotype'])
            for key, _, _ in STATES:
                weights = data[key].astype(float)
                # The weights are one unit-norm singular vector, so a session of
                # N cells has entries of order 1/sqrt(N); scaling by sqrt(N)
                # brings sessions of different sizes onto the same axis
                weights = weights * np.sqrt(len(weights))
                density, _ = np.histogram(weights, bins=WEIGHT_BINS,
                                          density=True)
                densities[key][genotype].append(density)

    for genotype in DRAW_ORDER:
        n = len(densities[STATES[0][0]][genotype])
        print('%s: %d sessions' % (config.GENOTYPE_TO_LAYER[genotype], n))
    return densities


def plot_figure(save=True):
    densities = load_weights()
    centres = WEIGHT_BINS[1:]

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, 2, sharey=True)
        fig.set_size_inches(6, 3)

        for ax, (key, title, panel) in zip(axs, STATES):
            # Every session faintly, then the means over the top
            for genotype in DRAW_ORDER:
                for density in densities[key][genotype]:
                    ax.plot(centres, density,
                            color=config.GENOTYPE_COLORS[genotype],
                            lw=0.4, alpha=0.3)
            for genotype in DRAW_ORDER:
                mean = np.mean(densities[key][genotype], axis=0)
                ax.plot(centres, mean, color=config.GENOTYPE_COLORS[genotype],
                        lw=2)
                print('Figure 5%s inset %s: peak density %.2f at weight %.2f'
                      % (panel, config.GENOTYPE_TO_LAYER[genotype],
                         mean.max(), centres[np.argmax(mean)]))

            ax.set_title(title, size=11)
            ax.set_xlabel('First dimension weights', size=11)

        axs[0].set_ylabel('Density', size=11)

    if save:
        config.save_fig(fig, name='figure_5gh_inset_first_dimension_weights',
                        subfolder='figure_5')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
