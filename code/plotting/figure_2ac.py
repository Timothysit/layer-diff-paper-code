"""
Figure 2A, 2C: population activity during stationary and movement periods.

(A) One example L2/3 session, drawn twice: once over the longest stationary
    stretch of the spontaneous period and once over the longest movement
    stretch.  Each block shows videographic motion energy on top, a pseudocolour
    raster of population activity with cells ordered by their correlation with
    movement, and the population mean activity below.
(C) The same for one example L5 session.

Stationary and movement bins are split at the 60th percentile of motion energy
within each session, and the longest run of consecutive bins on each side is
taken.  Both panels show the same number of time bins, so the one time scale bar
applies throughout.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/divide-by-mean/percentile-v5/*.npz
    Per-session soma activity during the spontaneous period (``cell_activity``)
    and the simultaneous motion energy in units of its own session mean
    (``motion_energy_zscored``, despite the name -- this variant of the analysis
    divides by the mean rather than z-scoring).  Only the two example sessions
    are read.

Usage
-----
    python -m plotting.figure_2ac
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as spimage
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
    'divide-by-mean', 'percentile-v5',
)

# Percentile of motion energy splitting stationary from movement bins
MOVEMENT_PERCENTILE = 60

SEGMENT_BINS = 27           # time bins drawn in each of the four rasters
TIME_BIN = 1.2              # s per bin, set when the activity was resampled
SCALEBAR_BINS = 5           # length of the time scale bar, ie. 6 s
SCALEBAR_CELLS = 500        # length of the cell-count scale bar
GAUSSIAN_SIGMAS = [2, 0.5]  # smoothing of the raster image, (cells, time)
VMIN, VMAX = -2, 2          # colour limits of the raster, in units of z-score

# The two example sessions.  ``start_bin`` is where inside each longest segment
# the drawn window begins, chosen by hand so that the segment is representative.
EXAMPLES = [
    dict(
        panel='A',
        session='TS035_2023-06-10_5',
        genotype='camkii',
        label='L2/3',
        mean_label=r'$\mu_{\mathrm{L2/3}}$',
        stationary_start_bin=10,
        movement_start_bin=0,
        gs_rows=(0, slice(1, 3), 3),
    ),
    dict(
        panel='C',
        session='TS020_2022-07-05_3',
        genotype='rbp4',
        label='L5',
        mean_label=r'$\mu_{\mathrm{L5}}$',
        stationary_start_bin=12,
        movement_start_bin=9,
        gs_rows=(4, slice(5, 7), 7),
    ),
]


def longest_run(indices):
    """The longest run of consecutive values in a sorted index array."""
    runs = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    return runs[int(np.argmax([len(run) for run in runs]))]


def load_example(example):
    """
    Load one example session and pick its stationary and movement windows.

    Returns the activity in each window (cells x SEGMENT_BINS) and the matching
    motion energy, with cells ordered by their correlation with movement.
    """
    path = os.path.join(
        SVCA_FOLDER, '%s_SVCA_spontaneous.npz' % example['session'])
    with np.load(path) as data:
        activity = data['cell_activity']
        motion_energy = data['motion_energy_zscored']

    threshold = np.percentile(motion_energy, MOVEMENT_PERCENTILE)
    windows = {}
    for state, condition, start_bin in [
            ('stationary', motion_energy < threshold,
             example['stationary_start_bin']),
            ('movement', motion_energy >= threshold,
             example['movement_start_bin'])]:
        segment = longest_run(np.where(condition)[0])
        if len(segment) < start_bin + SEGMENT_BINS:
            raise ValueError(
                'longest %s segment of %s is %d bins, too short to draw %d '
                'bins from bin %d'
                % (state, example['session'], len(segment), SEGMENT_BINS,
                   start_bin))
        windows[state] = segment[start_bin:start_bin + SEGMENT_BINS]

    # Cells are ordered by how well they follow movement during the movement
    # window, and that order is then used for both windows.
    movement_energy = motion_energy[windows['movement']].flatten()
    movement_activity = activity[:, windows['movement']]
    corr = np.array([
        sstats.pearsonr(movement_energy, movement_activity[cell_idx, :])[0]
        for cell_idx in np.arange(np.shape(movement_activity)[0])])
    sort_idx = np.argsort(corr)[::-1]

    print('%s (%s): %d cells, stationary and movement windows of %d bins'
          % (example['label'], example['session'], len(corr), SEGMENT_BINS))

    return {
        state: dict(
            activity=activity[sort_idx][:, window],
            motion_energy=motion_energy[window],
        )
        for state, window in windows.items()
    }


def plot_figure(save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig = plt.figure()
        fig.set_size_inches(12, 6)
        gs = fig.add_gridspec(8, 8)

        # Stationary occupies the left half of the figure, movement the right
        columns = {'stationary': slice(0, 4), 'movement': slice(4, 8)}
        fig.text(0.285, 0.9, 'Stationary', size=11)
        fig.text(0.625, 0.9, 'Movement', size=11)

        for example in EXAMPLES:
            windows = load_example(example)
            motion_row, raster_rows, mean_row = example['gs_rows']
            color = config.GENOTYPE_COLORS[example['genotype']]
            axs = {}

            for state, column in columns.items():
                activity = windows[state]['activity']
                motion_energy = windows[state]['motion_energy']

                motion_ax = fig.add_subplot(gs[motion_row, column])
                raster_ax = fig.add_subplot(gs[raster_rows, column])
                mean_ax = fig.add_subplot(gs[mean_row, column])

                motion_ax.plot(motion_energy, color='black')

                raster_ax.imshow(
                    spimage.gaussian_filter(activity, sigma=GAUSSIAN_SIGMAS),
                    aspect='auto', vmin=VMIN, vmax=VMAX, cmap='bwr',
                    interpolation='none',
                    extent=[0, SEGMENT_BINS, 0, np.shape(activity)[0]])

                # Population rate: the mean activity over all recorded cells
                mean_ax.plot(np.mean(activity, axis=0), color=color)

                for ax in [motion_ax, raster_ax, mean_ax]:
                    ax.set_xticks([])
                    ax.spines['bottom'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                axs[state] = (motion_ax, raster_ax, mean_ax)

            # The two halves share their y scales, so heights are comparable
            for left_ax, right_ax in zip(axs['stationary'], axs['movement']):
                left_ax.sharey(right_ax)
                right_ax.set_yticks([])

            motion_ax, raster_ax, mean_ax = axs['stationary']
            raster_ax.set_ylabel(example['label'])
            raster_ax.yaxis.set_label_coords(-0.05, 0.5)
            mean_ax.set_ylabel(example['mean_label'], labelpad=20)

            # Scale bars, drawn at the left edge of the stationary column.  Both
            # rasters get a cell-count bar, since the two layers are drawn at
            # different numbers of cells; the shared scales are labelled once.
            raster_ax.plot([0, 0], [0, SCALEBAR_CELLS], color='black')
            raster_ax.text(-1.25, 0, '%d units' % SCALEBAR_CELLS,
                           size=11, rotation=90)

            if example is EXAMPLES[0]:
                motion_ax.plot([0, 0], [1, 2], color='black')
                motion_ax.text(1, 1.25, '2X mean', size=11, va='center')
                motion_ax.text(0, 1.6, 'Motion energy', size=11)
                mean_ax.plot([0, 0], [-1, 0], color='black')
                mean_ax.text(-1.25, -1, '1 std', size=11, color='black',
                             rotation=90)
                mean_ax.plot([0, SCALEBAR_BINS], [-1, -1], color='black')
                # Offset in points from the bar itself, rather than absolute
                # figure coordinates, so it stays put as the bbox changes
                mean_ax.annotate(
                    '%g s' % (SCALEBAR_BINS * TIME_BIN),
                    xy=(SCALEBAR_BINS / 2, -1), xytext=(0, -6),
                    textcoords='offset points', ha='center', va='top',
                    size=11, annotation_clip=False)
                colorbar_image = raster_ax.get_images()[0]

        cbar_ax = fig.add_axes([0.92, 0.3, 0.02, 0.4])
        cbar = fig.colorbar(colorbar_image, cbar_ax)
        cbar.set_ticks([VMIN, 0, VMAX])
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(axis='y', length=0)
        cbar.set_label('Activity (z-scored)', size=11)

    if save:
        config.save_fig(fig, name='figure_2ac_stationary_vs_movement_raster',
                        subfolder='figure_2')

    return fig


def main():
    plot_figure()


if __name__ == '__main__':
    main()
