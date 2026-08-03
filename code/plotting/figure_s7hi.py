"""
Figure S7H-I: do the 4-pixel ROIs still report the same cells?

Reading each soma from the central four pixels of its Suite2p ROI removes the
size-to-noise relationship of panels C to E, but only helps if the smaller
readout still tracks the cell it came from.  Both panels compare matched pairs
-- a cell's 4-pixel trace against its own full-ROI trace -- with mismatched ones,
taken by shifting the cell identity by one.

(H) One example imaging plane, every cell.  The matched correlations sit near
    0.8 and the mismatched ones near 0.1: the two distributions barely overlap.
(I) The mean of each against the other, one dot per mouse.  Every point lies far
    below the unity line, in both layers.

Inputs
------
roi-pixel-correlation/roi_pixel_correlation.npz
    The two diagonals of the example plane, and the mean of each per plane with
    that plane's depth and genotype.  Written by
    ``code/analysis/extract_roi_pixel_correlation.py``.

Usage
-----
    python -m plotting.figure_s7hi
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sciplotlib.style as splstyle

from . import config


CORRELATION_NPZ = config.data_path('roi-pixel-correlation',
                                   'roi_pixel_correlation.npz')

# Bins of the panel H histogram
HISTOGRAM_BINS = np.linspace(0, 1, 100)


def load_correlations():
    if not os.path.exists(CORRELATION_NPZ):
        raise FileNotFoundError(
            '%s not found.\nRun code/analysis/extract_roi_pixel_correlation.py, '
            'or unpack the published data into %s.'
            % (CORRELATION_NPZ, config.DATA_ROOT))
    with np.load(CORRELATION_NPZ, allow_pickle=True) as npz:
        data = {key: npz[key] for key in npz.files}

    per_plane = pd.DataFrame({
        key: data[key] for key in
        ['subject', 'exp_date', 'exp_num', 'plane', 'genotype',
         'depth_rel_surface', 'mean_matched', 'mean_unmatched']
    })
    return data, per_plane


def plot_panel_h(data, save=True):
    """Matched and mismatched correlations of one example plane."""
    matched = data['example_matched']
    unmatched = data['example_unmatched']

    print('Figure S7H (example plane %s)' % data['example_id'])
    print('  %d cells; mean matched %.4f, mean unmatched %.4f'
          % (len(matched), np.nanmean(matched), np.nanmean(unmatched)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        ax.hist(matched, HISTOGRAM_BINS, lw=0, color='black', alpha=0.9,
                label='Matched')
        ax.hist(unmatched, HISTOGRAM_BINS, lw=0, color='gray', alpha=0.9,
                label='Unmatched')
        ax.legend()
        ax.set_xlabel('Correlation between suite2p ROIs and pixels', size=11)
        ax.set_ylabel('Number of cells', size=11)

    if save:
        config.save_fig(fig, name='figure_s7h_roi_pixel_correlation_histogram',
                        subfolder='figure_s7')

    return fig, ax


def plot_panel_i(per_plane, save=True):
    """Mean mismatched against mean matched correlation, one dot per mouse."""
    print('Figure S7I (one dot per mouse)')

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for genotype in ['camkii', 'rbp4']:
            depth_min, depth_max = config.LAYER_DEPTH_RANGE[genotype]
            # Only the planes that sit in this mouse line's soma window
            somata = per_plane.loc[
                (per_plane['genotype'] == genotype)
                & (per_plane['depth_rel_surface'] >= depth_min)
                & (per_plane['depth_rel_surface'] <= depth_max)
            ]
            per_mouse = somata.groupby('subject')[
                ['mean_matched', 'mean_unmatched']].mean()
            ax.scatter(per_mouse['mean_matched'], per_mouse['mean_unmatched'],
                       color=config.GENOTYPE_COLORS[genotype], s=20)
            print('  %-6s %d mice, mean matched %.4f, mean unmatched %.4f'
                  % (genotype, len(per_mouse),
                     per_mouse['mean_matched'].mean(),
                     per_mouse['mean_unmatched'].mean()))

        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        unity = np.linspace(0, 1, 100)
        ax.plot(unity, unity, linestyle='--', color='gray')
        ax.set_xlabel('Mean matched correlation', size=11)
        ax.set_ylabel('Mean unmatched correlation', size=11)

    if save:
        config.save_fig(fig, name='figure_s7i_matched_vs_unmatched_correlation',
                        subfolder='figure_s7')

    return fig, ax


def main():
    data, per_plane = load_correlations()
    plot_panel_h(data)
    plot_panel_i(per_plane)


if __name__ == '__main__':
    main()
