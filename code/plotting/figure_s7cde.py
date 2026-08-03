"""
Figure S7C-E: cell size against noise level, before and after controlling for it.

Bigger somata average over more pixels, so their fluorescence is less noisy.
That matters because the study selects cells by noise level: if size and noise go
together, the selection quietly prefers large cells, and any layer difference in
soma size leaks into every comparison.  These panels measure the relationship and
show that it goes away once every cell is read out from the same number of
pixels.

(C) Noise level against soma area for one example mouse of each layer, with an
    exponential decay fit (y = A exp(-x/b) + C) by Levenberg-Marquardt.  Noise
    falls steeply with size in both.
(D) Those fits for every mouse, from the full Suite2p ROI.  All nine curves
    decay.
(E) The same after taking each cell's activity from the central four pixels of
    its ROI instead, so every cell is read out from an equal area.  The curves
    are flat, and several rise: size no longer predicts noise.

Panel C selects by mouse rather than by session, so each of its two scatters
pools every session of that mouse; the legend calls them example sessions.

Panels D and E fit over cells of 10 to 250 um^2, panel C over all of them, which
is why C's curves start higher than the ones in D.

Inputs
------
single-roi-noise-level/*roi_noise_level.csv
    One csv per imaging plane, one row per ROI: the imaging noise level and the
    soma area, for the full Suite2p ROI.
single-roi-noise-level/use_coord/*.csv
    The same for the central-four-pixel readout.

Usage
-----
    python -m plotting.figure_s7cde
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sciplotlib.style as splstyle
from scipy.optimize import curve_fit

from . import config


FULL_ROI_FOLDER = config.data_path('single-roi-noise-level')
FOUR_PIXEL_FOLDER = config.data_path('single-roi-noise-level', 'use_coord')

# The mice with a soma-size measurement in both readouts
RBP4_MICE = ['TS020', 'TS022', 'TS023', 'TS034']
CAMKII_MICE = ['TS026', 'TS027', 'TS021', 'TS032', 'TS035']
ALL_MICE = ['TS020', 'TS022', 'TS023', 'TS026', 'TS027', 'TS021', 'TS032',
            'TS034', 'TS035']

# The example mouse of each layer in panel C
EXAMPLE_MICE = [('TS021', 'camkii'), ('TS020', 'rbp4')]

# Cells outside this size range are left out of the fits of D and E
FIT_SIZE_RANGE = (10, 250)

# Noise levels above this are rejected as failed extractions
MAX_NOISE = 100

# Starting point of the exponential fit: amplitude, decay rate, offset
INITIAL_GUESS = (1, 0.005, 25)
MAX_FEV = 2000

ROI_TYPE_TITLES = [('roi', 'Full ROI'), ('roi-pixel', '4-pixel ROI')]


def exp_decay(size, amplitude, rate, offset):
    """Exponential decay of noise level with soma area."""
    return amplitude * np.exp(-rate * size) + offset


def load_noise_levels():
    """The per-ROI noise levels of both readouts, as one dataframe."""
    full_paths = sorted(glob.glob(os.path.join(FULL_ROI_FOLDER,
                                               '*roi_noise_level.csv')))
    four_pixel_paths = sorted(glob.glob(os.path.join(FOUR_PIXEL_FOLDER, '*.csv')))
    if not full_paths or not four_pixel_paths:
        raise FileNotFoundError(
            'Noise level csvs not found under %s\n'
            'Unpack the published data into %s, or point LAYER_DIFF_DATA at '
            'your copy.' % (FULL_ROI_FOLDER, config.DATA_ROOT))

    full_roi_df = pd.concat([pd.read_csv(x) for x in full_paths])
    four_pixel_df = pd.concat([pd.read_csv(x) for x in four_pixel_paths])
    return full_roi_df, pd.concat([full_roi_df, four_pixel_df])


def subset_mouse(df, mouse, genotype, size_range=None):
    """One mouse's somata of its own layer, within the fitted size range."""
    depth_min, depth_max = config.LAYER_DEPTH_RANGE[genotype]
    subset = df.loc[
        (df['subject'] == mouse)
        & (df['depth_rel_surface'] >= depth_min)
        & (df['depth_rel_surface'] <= depth_max)
        & (df['Noise'] >= 0)
        & (df['Noise'] <= MAX_NOISE)
    ]
    if size_range is not None:
        subset = subset.loc[(subset['CellSize'] > size_range[0])
                            & (subset['CellSize'] < size_range[1])]
    return subset.dropna(subset=['CellSize', 'Noise'])


def fit_size_vs_noise(df):
    params, _ = curve_fit(exp_decay, df['CellSize'], df['Noise'],
                          p0=INITIAL_GUESS, maxfev=MAX_FEV)
    return params


def plot_panel_c(full_roi_df, save=True):
    """Noise against soma area for one example mouse of each layer."""
    subsets = [subset_mouse(full_roi_df, mouse, genotype)
               for mouse, genotype in EXAMPLE_MICE]

    print('Figure S7C (example mice, full ROI)')

    # Both panels share one fitted x range, spanning the two mice together
    pooled_size = pd.concat(subsets)['CellSize']
    size_grid = np.linspace(pooled_size.min(), pooled_size.max(), 100)

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, axs = plt.subplots(1, 2, sharex=True, sharey=True)
        fig.set_size_inches(8, 4)

        for ax, subset, (mouse, genotype) in zip(axs, subsets, EXAMPLE_MICE):
            ax.scatter(subset['CellSize'], subset['Noise'], s=4, lw=0,
                       color=config.GENOTYPE_COLORS[genotype])
            params = fit_size_vs_noise(subset)
            ax.plot(size_grid, exp_decay(size_grid, *params), color='black')
            ax.set_xlabel(r'Cell size ($\mu$M$^2$)', size=11)
            print('  %s (%s): %d cells, A = %.2f, rate = %.4f, offset = %.2f'
                  % (mouse, genotype, len(subset), *params))

        axs[0].set_ylabel('Noise (%)', size=11)

    if save:
        config.save_fig(fig, name='figure_s7c_noise_vs_cell_size_example',
                        subfolder='figure_s7')

    return fig, axs


def plot_panels_de(noise_df, save=True):
    """The fitted curve of every mouse, for each of the two readouts."""
    size_grid = np.linspace(*FIT_SIZE_RANGE, 100)

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, axs = plt.subplots(1, 2, sharex=True, sharey=True)
        fig.set_size_inches(8, 4)

        for ax, (roi_type, title), panel in zip(axs, ROI_TYPE_TITLES, 'DE'):
            roi_type_df = noise_df.loc[noise_df['roi_type'] == roi_type]
            print('Figure S7%s (%s)' % (panel, title))

            for mouse in ALL_MICE:
                genotype = 'rbp4' if mouse in RBP4_MICE else 'camkii'
                subset = subset_mouse(roi_type_df, mouse, genotype,
                                      size_range=FIT_SIZE_RANGE)
                params = fit_size_vs_noise(subset)
                ax.plot(size_grid, exp_decay(size_grid, *params),
                        color=config.GENOTYPE_COLORS[genotype])
                print('  %-6s %-6s %5d cells, A = %9.2f, rate = %8.5f, '
                      'offset = %8.2f' % (mouse, genotype, len(subset), *params))

            ax.set_title(title, size=11)

        axs[0].set_ylabel('Noise (%)', size=11)
        axs[0].set_xlabel(r'Cell area ($\mu M^2$)', size=11)

    if save:
        config.save_fig(fig, name='figure_s7de_noise_vs_cell_size_fits',
                        subfolder='figure_s7')

    return fig, axs


def main():
    full_roi_df, noise_df = load_noise_levels()
    plot_panel_c(full_roi_df)
    plot_panels_de(noise_df)


if __name__ == '__main__':
    main()
