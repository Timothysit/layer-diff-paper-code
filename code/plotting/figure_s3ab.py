"""
Figure S3A-B: an example Neuropixels recording during spontaneous activity.

(A) Motion energy over one spontaneous period, above rasters of the layer 2/3
    and layer 5 units recorded on the same probe.  Units are sorted by how
    strongly they correlate with the motion trace, so the layer 2/3 raster fades
    from movement-locked at the top to movement-independent at the bottom while
    the layer 5 raster stays uniform -- the ephys counterpart of Figure 1A.
(B) The distribution of those correlations, for the same recording.

Panel A draws a 200 s window from AL032_2020-03-05 in 1.2 s bins.  Panel B uses
the same bin width, which is why it reads the 1.2 s folder while panels C-F,
in figure_s3.py, read the 0.3 s one.

The probe schematic beside panel A is drawn by hand and is not produced here.

Inputs
------
example-npx-raster/AL032_2020-03-05_npx_raster.npz
    Binned spikes, resampled motion energy and unit depths for the spontaneous
    period, written by ``code/analysis/extract_example_npx_raster.py``.
neuropixel-filmworld/movement_corr/time-bin-1p2/*.csv
    One row per unit: its correlation with the first motion SVD during the
    spontaneous period, and its depth.

Usage
-----
    python -m plotting.figure_s3ab
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config


EXAMPLE_EXP = 'AL032_2020-03-05'

RASTER_FOLDER = config.data_path('example-npx-raster')

# 1.2 s bins here, unlike the 0.3 s of panels C-F
MOVEMENT_CORR_FOLDER = config.data_path(
    'neuropixel-filmworld', 'movement_corr', 'time-bin-1p2')

# Depth relative to the layer 4 boundary, as everywhere in the ephys panels
NPX_LAYERS = [
    ('camkii', 'Layer 2/3', lambda depth: depth <= 0),
    ('rbp4', 'Layer 5', lambda depth: depth >= 190),
]

# A 200 s window into the spontaneous period, in recording time
SUBSET_TIME_RANGE = [980, 1180]
COLOR_RANGE = [-2, 2]
SCALE_BAR_SECONDS = 10

CORR_BINS = 30
# Where the mean markers and their labels sit, in units of cell counts
SCATTER_Y_LOC = 12
TEXT_Y_LOC = 12.4
# Labels are tilted when the two means are closer together than this, so they do
# not run into each other
MIN_LABEL_SEPARATION = 0.08


def load_raster():
    """The binned spontaneous period of the example recording."""
    path = os.path.join(RASTER_FOLDER, '%s_npx_raster.npz' % EXAMPLE_EXP)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            'No file at %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.  To rebuild it '
            'from the raw recording, run '
            'code/analysis/extract_example_npx_raster.py.'
            % (path, config.DATA_ROOT))

    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def sort_by_movement_correlation(activity, motion):
    """
    Z-score each unit over time and order them by correlation with movement.

    Sorting is done within a layer, so the two rasters are each ordered on their
    own and the gradient in one is not imposed by the other.
    """
    zscored = sstats.zscore(activity, axis=0)
    corr = np.array([sstats.pearsonr(zscored[:, n], motion)[0]
                     for n in range(zscored.shape[1])])
    return zscored, np.argsort(corr)[::-1], corr


def plot_panel_a(session, save=True):
    """Panel A: the motion trace above one raster per layer."""
    time_bins = session['time_bins']
    motion = session['motion_svd_1']
    depth = session['depth']

    in_window = np.where((time_bins >= SUBSET_TIME_RANGE[0])
                         & (time_bins <= SUBSET_TIME_RANGE[1]))[0]

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(3, 1, sharex=True)
        fig.set_size_inches(12, 3)

        axs[0].plot(time_bins[in_window], motion[in_window], color='black', lw=1)

        image = None
        for ax, (genotype, label, in_layer) in zip(axs[1:], NPX_LAYERS):
            activity = session['activity'][:, in_layer(depth)]
            zscored, sort_idx, corr = sort_by_movement_correlation(
                activity, motion)
            print('Figure S3A %s: %d units, correlation with movement '
                  '%.3f to %.3f' % (label, len(sort_idx), corr.min(),
                                    corr.max()))

            image = ax.imshow(
                zscored[in_window, :][:, sort_idx].T,
                extent=[SUBSET_TIME_RANGE[0], SUBSET_TIME_RANGE[-1],
                        1, len(sort_idx)],
                vmin=COLOR_RANGE[0], vmax=COLOR_RANGE[1],
                aspect='auto', cmap='bwr')
            ax.set_ylabel(label, size=11,
                          color=config.GENOTYPE_COLORS[genotype])

        for ax in axs:
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

        axs[0].text(0, 0.7, 'Motion SVD 1', size=8, transform=axs[0].transAxes)

        cbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.4])
        cbar = fig.colorbar(image, cbar_ax)
        cbar.outline.set_visible(False)
        cbar_ax.tick_params(length=0)
        cbar.set_ticks(COLOR_RANGE[:1] + [0] + COLOR_RANGE[1:])
        cbar.set_label('Activity (z-score)', size=11)

        axs[2].plot([SUBSET_TIME_RANGE[0],
                     SUBSET_TIME_RANGE[0] + SCALE_BAR_SECONDS],
                    [-20, -20], color='black')
        axs[2].text(SUBSET_TIME_RANGE[0] + SCALE_BAR_SECONDS / 2, -15,
                    '%d s' % SCALE_BAR_SECONDS, ha='center', color='black')

    if save:
        config.save_fig(fig, name='figure_s3a_example_npx_movement_raster',
                        subfolder='figure_s3')

    return fig


def load_movement_corr():
    """Per-unit movement correlations for the example recording."""
    paths = sorted(glob.glob(os.path.join(MOVEMENT_CORR_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (MOVEMENT_CORR_FOLDER, config.DATA_ROOT))

    unit_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    unit_df = unit_df.loc[(unit_df['period'] == 'spontaneous')
                          & (unit_df['expID'] == EXAMPLE_EXP)]
    return unit_df


def plot_panel_b(unit_df, save=True):
    """Panel B: the correlations of panel A's units, one histogram per layer."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        per_layer = [(genotype, label,
                      unit_df.loc[in_layer(unit_df['depth'])]['corr'].values)
                     for genotype, label, in_layer in NPX_LAYERS]

        means = [np.mean(values) for _, _, values in per_layer]
        rotation = 0 if np.abs(means[0] - means[1]) > MIN_LABEL_SEPARATION else 45

        for (genotype, label, values), mean in zip(per_layer, means):
            color = config.GENOTYPE_COLORS[genotype]
            ax.hist(values, bins=CORR_BINS, color=color, alpha=0.6, lw=0)

            # A marker at the mean, labelled above it
            ax.scatter(mean, SCATTER_Y_LOC, color=color, s=30, marker='v',
                       clip_on=False)
            ax.text(mean, TEXT_Y_LOC, label, color=color, size=7, ha='center',
                    va='bottom', rotation=rotation)
            print('Figure S3B %s: %d units, mean correlation %.3f'
                  % (label, len(values), mean))

        ax.set_xlabel('Correlation', size=11)
        ax.set_ylabel('Number of cells', size=11)

    if save:
        config.save_fig(fig,
                        name='figure_s3b_example_npx_movement_corr_histogram',
                        subfolder='figure_s3')

    return fig


def main():
    plot_panel_a(load_raster())
    plot_panel_b(load_movement_corr())


if __name__ == '__main__':
    main()
