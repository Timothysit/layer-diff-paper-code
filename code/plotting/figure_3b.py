"""
Figure 3B: shared variance component traces in one L2/3 and one L5 session.

Four shared variance components (SVCs) of each example session, projected onto
each of the two halves of the neurons ('cell set 1' and 'cell set 2') and shown
over held-out testing time points from the stationary period.  The r value on
each trace is the Pearson correlation between the two cell sets, which is how
reliably that component is shared across the population.

The first component is closely shared in both layers; the higher components stay
reliable in L5 while falling away in L2/3.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    Per-session SVC projections of each neuron half over the stationary period
    (``non_movement_ntrain_SVC_projection``, ``non_movement_ntest_SVC_projection``)
    and the indices of the held-out testing bins (``non_movement_itest``).
    Only the two example sessions are read.

Usage
-----
    python -m plotting.figure_3b
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

SVCS_TO_PLOT = [0, 9, 19, 29]  # zero-based; labelled SVC 1, 10, 20, 30
N_TEST_BINS = 70               # bins drawn, ie. 84 s at 1.2 s per bin
TIME_BIN = 1.2
SCALEBAR_BINS = 10             # length of the time scale bar, ie. 12 s

# One example session per layer, left column first.  ``test_start`` selects
# where in the held-out testing bins the drawn window begins.
EXAMPLES = [
    dict(session='TS021_2022-08-24_1', title='Layer 2/3', test_start=0),
    dict(session='TS020_2022-07-05_3', title='Layer 5', test_start=10),
]

# The two halves of the neurons, and the colour each is drawn in
CELL_SETS = [
    ('Cell set 1', 'non_movement_ntrain_SVC_projection', 'black'),
    ('Cell set 2', 'non_movement_ntest_SVC_projection', 'gray'),
]


def load_example(example):
    """SVC projections of both cell sets over the drawn testing window."""
    path = os.path.join(
        SVCA_FOLDER, '%s_SVCA_spontaneous.npz' % example['session'])
    with np.load(path) as data:
        start = example['test_start']
        test_bins = data['non_movement_itest'][start:start + N_TEST_BINS]
        return {key: data[key][:, test_bins] for _, key, _ in CELL_SETS}


def plot_figure(save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(len(SVCS_TO_PLOT), len(EXAMPLES))
        fig.set_size_inches(6, 4)

        for col, example in enumerate(EXAMPLES):
            projections = load_example(example)
            axs[0, col].set_title(example['title'], size=11)

            for row, svc_idx in enumerate(SVCS_TO_PLOT):
                ax = axs[row, col]
                traces = []
                for _, key, color in CELL_SETS:
                    trace = projections[key][svc_idx, :]
                    ax.plot(trace, color=color, lw=1.5)
                    traces.append(trace)

                r_val, _ = sstats.pearsonr(*traces)
                ax.text(0, 0.95, '$r=%.2f$' % r_val, size=11,
                        transform=ax.transAxes)

                print('%s SVC %d: r = %.4f'
                      % (example['title'], svc_idx + 1, r_val))

            for row, svc_idx in enumerate(SVCS_TO_PLOT):
                axs[row, 0].set_ylabel('SVC %d' % (svc_idx + 1), size=11)

        for text_y, (label, _, color) in zip([1.0, 0.8], CELL_SETS):
            axs[0, 0].text(0.8, text_y, label, color=color,
                           transform=axs[0, 0].transAxes, size=11)

        axs[-1, 0].plot([0, SCALEBAR_BINS], [-4, -4], color='black')
        axs[-1, 0].text(SCALEBAR_BINS * 0.8, -5.5,
                        '%g seconds' % (SCALEBAR_BINS * TIME_BIN),
                        size=11, ha='center')

        for ax in axs.flatten():
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

    if save:
        config.save_fig(fig, name='figure_3b_example_svc_traces',
                        subfolder='figure_3')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
