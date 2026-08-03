"""
Figure S4G-H: what the camera sees, and how many neurons the movement takes.

(G) The mean motion energy of each pixel, z-scored across pixels, for one
    recording of each of the ten mice.  This is what the videographic motion
    energy used throughout the paper is computed from: the snout and whiskers
    move, the eye and the background do not.
(H) The correlation between observed and predicted motion energy against the
    number of neurons the prediction is regressed from, by layer.  Shading is
    the standard error over recordings, and the black bar marks subset sizes at
    which the layers differ.

Note on panel G.  The published panel has its two rows the wrong way round: its
loop fills the first row from the first key of the mouse-line dictionary, which
is ``rbp4``, while its labels call that row 'L2/3 mice'.  Every map in the
published top row is from an L5 mouse.  This script draws the rows the way the
labels read, L2/3 above L5, so it does not reproduce the published panel
pixel for pixel -- the two rows are swapped.

Note on panel H.  It is drawn from a 10-component regression, not the 40-
component one behind panels C to F, and from its own output folder.  The
manifest previously assumed the two shared a folder; they do not.

Inputs
------
twop-facemap-info/*.npz
    ``avgmotion``, the mean motion energy of each pixel over a recording.  One
    recording per mouse is published, which is all panel G draws.
movement_regression_results/PCA-10/*.csv
    One row per subset size per draw per recording: the correlation between
    observed and predicted motion energy when the prediction is regressed from
    the first 10 principal components of that many randomly chosen cells.

Usage
-----
    python -m plotting.figure_s4gh
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config


FACEMAP_FOLDER = config.data_path('twop-facemap-info')
SUBSET_REGRESSION_FOLDER = config.data_path(
    'movement_regression_results', 'PCA-10')

# One mouse per column of panel G, L2/3 on the top row and L5 below.  Only the
# mice that contributed to the movement analysis appear; TS040 has no facemap
# output and is not drawn.
PANEL_G_MICE = {
    'camkii': ['TS026', 'TS027', 'TS021', 'TS032', 'TS035'],
    'rbp4': ['TS020', 'TS022', 'TS023', 'TS034', 'TS037'],
}
PANEL_G_ROWS = ['camkii', 'rbp4']

# The camera was moved to the other side of the animal partway through, so the
# maps from this column on are mirrored to face the same way as the rest
FLIP_FROM_COLUMN = 3

MAP_VLIM = 2

# Panel H reads the zero-shift rows: the movement-regression output also carries
# the time-shifted fits that panels C to F are about
ZERO_SHIFT = 0
METRIC = 'pearsonr'
SIG_THRESHOLD = 0.05
SIG_BAR_HEIGHT = 0.6


def load_motion_energy_maps(folder=None):
    """One mean motion energy map per mouse, z-scored across its pixels."""
    folder = folder or FACEMAP_FOLDER
    maps = {}
    for genotype, mice in PANEL_G_MICE.items():
        for mouse in mice:
            paths = sorted(glob.glob(os.path.join(folder, '%s*.npz' % mouse)))
            if len(paths) == 0:
                raise FileNotFoundError(
                    'No facemap output for %s in %s\n'
                    'Download the analysis intermediates from figshare and '
                    'unpack them into %s, or point LAYER_DIFF_DATA at your copy.'
                    % (mouse, folder, config.DATA_ROOT))
            with np.load(paths[0], allow_pickle=True) as data:
                average_motion = data['avgmotion']
            maps[mouse] = ((average_motion - average_motion.mean())
                           / average_motion.std())
            print('Figure S4G %s (%s): %s'
                  % (mouse, config.GENOTYPE_TO_LAYER[genotype],
                     os.path.basename(paths[0])))
    return maps


def load_subset_regression(folder=None):
    """
    The zero-shift fit of every subset size, draw and recording.

    Each row is one draw of one subset size in one recording; the panel averages
    the draws within a recording before comparing the layers.
    """
    folder = folder or SUBSET_REGRESSION_FOLDER
    paths = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))

    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    df = df.loc[df['shift_val'] == ZERO_SHIFT].copy()
    df['genotype'] = [config.SUBJECT_TO_GENOTYPE[x] for x in df['subject']]

    print('Figure S4H: %d recordings, %d subset sizes, %d draws each'
          % (df.groupby(['subject', 'exp_date', 'exp_num']).ngroups,
             df['subset_neuron_count'].nunique(),
             df['subset_neuron_repeat'].nunique()))
    return df


def plot_panel_g(maps, save=True):
    """Panel G: the mean motion energy map of one recording per mouse."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        n_columns = max(len(mice) for mice in PANEL_G_MICE.values())
        fig, axs = plt.subplots(len(PANEL_G_ROWS), n_columns)
        fig.set_size_inches(6, 2)

        for row, genotype in enumerate(PANEL_G_ROWS):
            for column, mouse in enumerate(PANEL_G_MICE[genotype]):
                average_motion = maps[mouse]
                if column >= FLIP_FROM_COLUMN:
                    average_motion = np.fliplr(average_motion)

                image = axs[row, column].imshow(
                    average_motion, cmap='bwr', vmin=-MAP_VLIM, vmax=MAP_VLIM)
                axs[row, column].set_xticks([])
                axs[row, column].set_yticks([])
                axs[row, column].spines[:].set_visible(False)

            axs[row, 0].set_ylabel(
                '%s mice' % ('L2/3' if genotype == 'camkii' else 'L5'),
                size=11, color=config.GENOTYPE_COLORS[genotype])

        colorbar_ax = fig.add_axes([0.92, 0.3, 0.01, 0.5])
        colorbar = fig.colorbar(image, colorbar_ax)
        colorbar.set_label('Avg motion energy \n (z-scored)', size=9)
        colorbar.ax.tick_params(length=0)

    if save:
        config.save_fig(fig, name='figure_s4g_motion_energy_map_per_mouse',
                        subfolder='figure_s4')

    return fig


def plot_panel_h(df, save=True):
    """Panel H: prediction of movement against the number of neurons used."""
    subset_sizes = np.sort(df['subset_neuron_count'].unique())

    # The layers are compared on one number per mouse, the median over that
    # mouse's recordings and draws, as the original does
    p_vals = np.array([
        sstats.ranksums(
            *[df.loc[(df['subset_neuron_count'] == size)
                     & (df['genotype'] == genotype)]
                .groupby('subject')[METRIC].median().values
              for genotype in ['camkii', 'rbp4']]
        )[1]
        for size in subset_sizes
    ])
    significant = subset_sizes[p_vals < SIG_THRESHOLD]

    print('Figure S4H: layers differ at %s neurons'
          % (', '.join('%g' % s for s in significant)
             if len(significant) else 'no subset size'))
    for size, p_val in zip(subset_sizes, p_vals):
        print('  %4g neurons: p = %.4f' % (size, p_val))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for genotype in ['camkii', 'rbp4']:
            subset = df.loc[df['genotype'] == genotype]
            grouped = subset.groupby('subset_neuron_count')[METRIC]
            mean = grouped.mean()

            # The spread is over draws and recordings together, divided by the
            # root of the number of recordings, as the original does
            n_recordings = subset.groupby(
                ['subject', 'exp_date', 'exp_num']).ngroups
            sem = grouped.std() / np.sqrt(n_recordings)

            ax.plot(mean.index, mean.values,
                    color=config.GENOTYPE_COLORS[genotype])
            ax.fill_between(mean.index, mean - sem, mean + sem,
                            color=config.GENOTYPE_COLORS[genotype],
                            lw=0, alpha=0.3)

        if len(significant):
            ax.plot([significant[0], significant[-1]],
                    [SIG_BAR_HEIGHT, SIG_BAR_HEIGHT], color='black')
            ax.text(np.sqrt(significant[0] * significant[-1]),
                    SIG_BAR_HEIGHT + 0.01, r'$p < 0.05$', ha='center')

        ax.set_xscale('log')
        ax.set_xlabel('Number of neurons', size=11)
        ax.set_ylabel("Pearson's r", size=11)

    if save:
        config.save_fig(fig,
                        name='figure_s4h_movement_regression_per_n_neurons',
                        subfolder='figure_s4')

    return fig


def main():
    plot_panel_g(load_motion_energy_maps())
    plot_panel_h(load_subset_regression())


if __name__ == '__main__':
    main()
