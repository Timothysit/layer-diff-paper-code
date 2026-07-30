"""
Figure 2B, 2D: population coupling during stationary and movement periods.

(B) Histogram of the population coupling index -- each neuron's correlation with
    the population rate -- for one example L2/3 session, computed separately over
    stationary and over movement bins.
(D) The same for one example L5 session.

Coupling shifts down with movement in L2/3 and up with movement in L5, which is
the effect summarised across sessions in panels E and F.

Note that these are not the same two sessions drawn in panels A and C.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    Per-session population coupling of every cell, computed over movement bins
    (``movement_pop_coupling``) and over stationary bins
    (``non_movement_pop_coupling``).  Only the two example sessions are read.

Usage
-----
    python -m plotting.figure_2bd
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

COUPLING_BINS = np.linspace(0, 1, 100)

# One example session per layer, top row first
EXAMPLES = [
    dict(panel='B', session='TS021_2022-08-24_2', genotype='camkii',
         ylabel='L2/3 cells'),
    dict(panel='D', session='TS037_2023-07-15_3', genotype='rbp4',
         ylabel='L5 cells'),
]

# Each state's array in the npz, and the alpha it is drawn with
STATES = [
    ('Stationary', 'non_movement_pop_coupling', 0.5),
    ('Movement', 'movement_pop_coupling', 1.0),
]


def load_example(session):
    """Population coupling of every cell in one session, per behavioural state."""
    path = os.path.join(SVCA_FOLDER, '%s_SVCA_spontaneous.npz' % session)
    with np.load(path) as data:
        return {key: data[key] for _, key, _ in STATES}


def plot_figure(save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(2, 1, sharex=True)
        fig.set_size_inches(2, 4)

        for ax, example in zip(axs, EXAMPLES):
            coupling = load_example(example['session'])
            color = config.GENOTYPE_COLORS[example['genotype']]

            # Labelled in place rather than with a legend, as in the paper
            for text_y, (state, key, alpha) in zip([0.7, 0.6], STATES):
                counts, _ = np.histogram(coupling[key], bins=COUPLING_BINS)
                ax.plot(COUPLING_BINS[1:], counts, lw=1, color=color,
                        alpha=alpha)
                ax.text(0.6, text_y, state, color=color, alpha=alpha,
                        transform=ax.transAxes, size=11)

                print('Figure 2%s (%s) %s: median coupling %.4f over %d cells'
                      % (example['panel'], example['session'], state.lower(),
                         np.nanmedian(coupling[key]), len(coupling[key])))

            ax.set_ylabel(example['ylabel'], size=11)

        axs[-1].set_xlabel('Population coupling index', size=11)

    if save:
        config.save_fig(fig, name='figure_2bd_pop_coupling_histogram',
                        subfolder='figure_2')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
