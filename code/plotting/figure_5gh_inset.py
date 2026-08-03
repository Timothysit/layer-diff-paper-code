"""
Figure 5G-H insets: distribution of weights on the first shared dimension.

Each neuron has a weight on the first dimension of the subspace shared between
spontaneous and visual activity.  The weights are almost all of one sign, which
is what makes the overlap one-dimensional rather than a contrast between two
groups of cells.  One faint curve per session, with the mean over sessions drawn
on top, separately for stationary and movement periods.

Weights are divided by their own session mean before histogramming, which puts
the peak at 1 and makes sessions comparable despite the arbitrary sign and scale
of a singular vector.

Caveat
------
This panel is **reconstructed, not ported**.  The code that made the published
inset was a local edit that was never committed: the newest committed version
(cell 40 of the subspace-overlap notebook) draws three panels of un-normalised
weights on quite different axes.  The recipe here was recovered from the saved
output, ``SVC_cvPC_and_weights_v5_2025-06-23.svg`` in the paper folder, whose
paths have 99 vertices apiece -- hence the 100 bin edges below.

Reading the four mean curves back out of that svg and converting them through
its axis ticks gives the numbers to beat:

    peak density        L2/3     L5
    stationary          1.492    1.245
    movement            1.268    0.942

This script gets 1.58 and 1.23 for L2/3, within a few per cent, but 0.94 and
0.75 for L5 -- about a quarter short.  The stored weights were written in November 2024 and the
figure in June 2025, so they are most likely an older vintage that was
recomputed in between.  Compare against that svg before using this panel.

That conclusion was reached by elimination, so it is not worth re-testing:
seven normalisations (by the mean, sum, median, mean absolute value, and the
same applied to each half of the cells separately before concatenating), three
ways of forming the summary curve (mean and median over sessions, and pooling
every cell), and both stored copies of the weights were tried.  Every
combination leaves L2/3 about right and L5 too broad, and dropping the widest
L5 sessions closes only a third of the gap while taking N below the 16 the
legend reports.

An imaging-noise threshold was the most promising idea, since `noise <= 25`
drops 25 per cent of L5 cells against only 5 per cent of L2/3 -- exactly the
asymmetry the gap calls for.  It was tried, joining each session's weights to
its per-cell noise levels through `subset_cell_index` and `ntrain`/`ntest`, and
it moves the L5 peak by about two per cent where twenty-five are needed.  Cells
that are noisy carry weights near zero, so removing them barely changes the
shape once the weights are normalised.  The two stored copies also disagree with each other by roughly
a tenth on L2/3, which is independent evidence that these weights were
recomputed at least once.

Both copies also predate the figure: the overlap files are dated 2024-11-18 and
the SVCA files 2024-12-20, against a figure made 2025-06-23, and the second
machine has no copy of the overlap folder at all.

Recomputing does not help either, and this was checked rather than assumed.
Eleven stored SVCA runs exist under `spontaneous-movement-svca-somas`, spanning
several threshold settings from September 2024 to January 2025; every one of
them puts L2/3 and L5 further apart than the published panel does, with the
movement L5 peak between 0.59 and 0.70 against a published 0.97.  A fresh run
would be a twelfth draw from the same family: the cell split is randomised with
an unseeded `np.random.permutation`, but two independent runs agree on the group
mean to within about three per cent, so the draw is not what separates them.

Whatever the published panel did to bring the two layers closer together is not
recoverable from anything stored here.  Use the saved
`SVC_cvPC_and_weights_v5_2025-06-23.svg` if the published version is wanted.

Inputs
------
SVC_stim_response_overlap/*.npz
    Per-session weights of every cell on the first shared dimension, separately
    for movement (``movement_SVC1_weights``) and stationary
    (``non_movement_SVC1_weights``) periods.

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


WEIGHTS_FOLDER = config.data_path('SVC_stim_response_overlap')

# 100 edges, matching the 99 vertices of each curve in the saved figure
WEIGHT_BINS = np.linspace(-1, 3, 100)

# Behavioural state as stored, and the panel it belongs to
STATES = [
    ('non_movement_SVC1_weights', 'Stationary', 'G'),
    ('movement_SVC1_weights', 'Movement', 'H'),
]

# L5 drawn last, as in the panels it sits inside
DRAW_ORDER = ['camkii', 'rbp4']


def load_weights():
    """Per-session weight distributions, normalised by each session's mean."""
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
                # Dividing by the mean also fixes the arbitrary sign, since a
                # negative mean flips the distribution with it
                weights = weights / np.mean(weights)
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
