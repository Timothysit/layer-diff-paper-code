"""
Figure 1A-B: movement correlations in one example L2/3 and one example L5 session.

(A) Two rows, one per example session: videographic motion energy as a black
    trace, the population activity as a pseudocolour raster with cells ordered
    vertically by their correlation with motion energy, and -- to the right of
    the raster, on the same vertical axis -- the correlation itself, so the
    curve reads as the distribution of movement correlations in that session.
(B) The same two distributions drawn as histograms, with a triangle marking each
    session's mean movement correlation.

Both panels use the same per-cell correlations, computed over the whole
spontaneous (gray-screen) period; the raster in (A) shows a 200-bin (240 s)
segment of it.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    Per-session soma activity during the spontaneous period (``cell_activity``,
    cells x time bins of 1.2 s) and the simultaneously recorded, z-scored
    videographic motion energy (``motion_energy_zscored``).  Only the two
    example sessions are read.

Usage
-----
    python -m plotting.figure_1ab
"""

import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as spimage
import sciplotlib.style as splstyle

from . import config


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

# The two example sessions, top row first.  ``subset_start`` picks the segment of
# the spontaneous period that is drawn; the text positions are figure-relative
# and were chosen by hand to sit against each row.
EXAMPLES = [
    dict(
        session='TS021_2022-08-24_2',
        genotype='camkii',
        label='L2/3',
        subset_start=470,
        label_y=0.60,
        motion_scalebar_y=0.825,
        cell_scalebar_y=0.525,
        label_offset=0,
    ),
    dict(
        session='TS020_2022-07-04_3',
        genotype='rbp4',
        label='L5',
        subset_start=350,
        label_y=0.25,
        motion_scalebar_y=0.445,
        cell_scalebar_y=0.17,
        label_offset=0.05,  # nudged clear of the L2/3 label
    ),
]

SEGMENT_LENGTH = 200        # time bins drawn in the raster
TIME_BIN = 1.2              # s per bin, set when the activity was resampled
SCALEBAR_BINS = 20          # length of the time scale bar, ie. 24 s
SCALEBAR_CELLS = 300        # length of the cell-count scale bar
GAUSSIAN_SIGMAS = [2, 0.5]  # smoothing of the raster image, (cells, time)
VMIN, VMAX = -2, 2          # colour limits of the raster, in units of z-score

CORR_BINS = np.linspace(-0.2, 0.5, 50)  # histogram bins of panel B
TRIANGLE_Y = 0.10                       # height of the mean markers in panel B


def vcorrcoef(activity, movement):
    """Pearson correlation of every row of ``activity`` with ``movement``."""
    activity_mean = np.mean(activity, axis=1).reshape(-1, 1)
    movement_mean = np.mean(movement)
    numerator = np.sum(
        (activity - activity_mean) * (movement - movement_mean), axis=1)
    denominator = np.sqrt(
        np.sum((activity - activity_mean) ** 2, axis=1)
        * np.sum((movement - movement_mean) ** 2))
    return numerator / denominator


def load_examples():
    """
    Load both example sessions, as the entries of ``EXAMPLES`` with the session's
    activity (z-scored per cell over the spontaneous period), its z-scored motion
    energy, and each cell's correlation with that movement added.
    """
    examples = []
    for example in EXAMPLES:
        path = os.path.join(
            SVCA_FOLDER, '%s_SVCA_spontaneous.npz' % example['session'])
        with np.load(path) as data:
            activity = data['cell_activity']
            motion_energy = data['motion_energy_zscored'].flatten()

        activity = ((activity - np.mean(activity, axis=1).reshape(-1, 1))
                    / np.std(activity, axis=1).reshape(-1, 1))
        corr = vcorrcoef(activity, motion_energy)

        print('%s (%s): %d cells, mean r = %.4f'
              % (example['label'], example['session'], len(corr),
                 np.nanmean(corr)))

        examples.append(dict(example, activity=activity,
                             motion_energy=motion_energy, corr=corr))

    return examples


def plot_panel_a(examples, save=True):
    with plt.style.context(splstyle.get_style('nature-reviews')):
        # Keep text as text in the svg, so the panel stays editable on assembly
        plt.rcParams['svg.fonttype'] = 'none'

        fig = plt.figure()
        fig.set_size_inches(10, 3)
        gs = fig.add_gridspec(8, 9)

        # Each row is a motion-energy trace, a raster below it, and a
        # correlation curve in the last column beside the raster.
        row_gs = [(0, slice(1, 4)), (4, slice(5, 8))]
        raster_axs, corr_axs = [], []

        for example, (motion_row, raster_rows) in zip(examples, row_gs):
            activity = example['activity']
            motion_energy = example['motion_energy']
            corr = example['corr']
            sort_idx = np.argsort(corr)[::-1]
            num_cell = np.shape(activity)[0]

            segment = slice(example['subset_start'],
                            example['subset_start'] + SEGMENT_LENGTH)

            motion_ax = fig.add_subplot(gs[motion_row, 0:-1])
            raster_ax = fig.add_subplot(gs[raster_rows, 0:-1])
            corr_ax = fig.add_subplot(gs[raster_rows, -1])

            motion_ax.plot(motion_energy[segment], color='black')

            # Smoothing across cells and time makes the population events
            # legible at this figure size.
            raster = spimage.gaussian_filter(
                activity[sort_idx, segment], sigma=GAUSSIAN_SIGMAS)
            im = raster_ax.imshow(raster, vmin=VMIN, vmax=VMAX, aspect='auto',
                                  cmap='bwr', interpolation='none')

            corr_ax.plot(corr[sort_idx], np.arange(num_cell),
                         color=config.GENOTYPE_COLORS[example['genotype']])
            corr_ax.axvline(0, linestyle='--', color='gray', lw=1, zorder=-3)
            corr_ax.set_xlabel(r'$r$')
            corr_ax.tick_params(axis='x', length=3, labelsize=11)

            for ax in [motion_ax, raster_ax, corr_ax]:
                ax.spines['left'].set_visible(False)
                ax.set_yticks([])
            for ax in [motion_ax, raster_ax]:
                ax.spines['bottom'].set_visible(False)
                ax.set_xticks([])

            motion_ax.sharex(raster_ax)
            corr_ax.sharey(raster_ax)

            # Scale bars, drawn just outside the left edge of each axis
            motion_ax.plot([-2, -2], [0, 5], color='black')
            fig.text(0.155, example['motion_scalebar_y'], '5X mean',
                     size=11, ha='right')
            raster_ax.plot([-1, -1], [num_cell, num_cell - SCALEBAR_CELLS],
                           color='black')
            fig.text(0.07, example['cell_scalebar_y'],
                     '%d units' % SCALEBAR_CELLS, size=11, color='black')
            fig.text(0.14, example['label_y'], example['label'],
                     size=11, color='black', ha='center')

            # Dotted lines tying the top and bottom of the raster to the same
            # cells on the correlation curve
            for raster_y, corr_xy in [(1, (0.5, 0)),
                                      (num_cell - 1, (-0.15, num_cell))]:
                corr_ax.add_artist(mpl.patches.ConnectionPatch(
                    xyA=(SEGMENT_LENGTH - 1, raster_y), xyB=corr_xy,
                    coordsA='data', coordsB='data',
                    axesA=raster_ax, axesB=corr_ax,
                    color='gray', linestyle=':', lw=1))

            raster_axs.append(raster_ax)
            corr_axs.append(corr_ax)

        raster_axs[0].sharex(raster_axs[1])
        corr_axs[0].sharex(corr_axs[1])
        corr_axs[0].set_xticks([0, 0.5])

        fig.text(0.1, 0.9, 'Motion energy', size=11)

        # Time scale bar, above the bottom raster
        bottom_raster = raster_axs[-1]
        num_cell_l5 = bottom_raster.get_images()[0].get_array().shape[0]
        bottom_raster.plot([0, SCALEBAR_BINS], [num_cell_l5 * 1.05] * 2,
                           color='black')
        bottom_raster.text(SCALEBAR_BINS / 2, num_cell_l5 * 1.25,
                           '%g s' % (SCALEBAR_BINS * TIME_BIN),
                           size=11, ha='center')

        cbar_ax = fig.add_axes([0.925, 0.32, 0.01, 0.3])
        cbar = fig.colorbar(im, cbar_ax)
        cbar.set_label('Activity (z-score)', size=11)
        cbar.outline.set_visible(False)
        cbar_ax.tick_params(axis='y', length=0)

    if save:
        config.save_fig(fig, name='figure_1a_example_movement_raster',
                        subfolder='figure_1')

    return fig


def plot_panel_b(examples, save=True):
    """Histograms of the same two sessions' movement correlations."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        for example in examples:
            corr = example['corr']
            counts, _ = np.histogram(corr, bins=CORR_BINS)
            color = config.GENOTYPE_COLORS[example['genotype']]

            # Plotted against the upper edge of each bin, as in the paper
            ax.plot(CORR_BINS[1:], counts / len(corr), color=color)

            # A triangle at the session's mean correlation, labelled above it
            mean_corr = np.nanmean(corr)
            ax.scatter(mean_corr, TRIANGLE_Y, color=color, s=30, marker='v')
            ax.text(mean_corr + example['label_offset'], TRIANGLE_Y + 0.003,
                    config.GENOTYPE_TO_LAYER[example['genotype']], color=color,
                    size=11, ha='center', va='bottom')

        ax.axvline(0, linestyle='--', zorder=-5, lw=1, color='gray', ymax=0.95)
        ax.set_ylabel('Proportion of cells', size=12)
        ax.set_xlabel('Movement correlation', size=11)

    if save:
        config.save_fig(fig, name='figure_1b_movement_corr_histogram',
                        subfolder='figure_1')

    return fig


def main():
    examples = load_examples()
    plot_panel_a(examples)
    plot_panel_b(examples)


if __name__ == '__main__':
    main()
