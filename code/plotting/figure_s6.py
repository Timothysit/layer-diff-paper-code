"""
Figure S6: visual responses in the electrophysiology recordings.

The imaging result of Figure 4 -- video onsets drive L2/3 more strongly than L5
-- is repeated here in the Neuropixels data, where the two layers are recorded
at once on the same probe.

(A) Population raster of the video response, L2/3 above L5, pooled over the
    eight recordings and sorted within each layer by the mean response.
(B) Cumulative histogram of each unit's video onset response, by layer.  The
    L2/3 curve lies to the right: more of its units respond, and more strongly.
(C) The same response averaged within each recording.  One dot per recording,
    compared with a rank-sum test across recordings and with a mixed effects
    model over units.

**The three panels do not use the same quantification.** The video response is
stored twice over, once in raw firing rate (spikes/s) and once z-scored, and the
published figure draws panel A from the first and panels B and C from the
second.  They disagree about the result: z-scored, the mean response is 0.099 in
L2/3 against 0.063 in L5, which is what B, C and the paper report; in raw firing
rate it is 0.058 in L2/3 against 0.164 in L5, the opposite way round.  So the
published panel A illustrates the reverse of the effect the panels beside it
measure, and its colour bar, labelled 'Activity (z-scored)' in the assembled
figure, is in spikes/s.

**The z-scored panel A is the one to use, and is what this script writes as
`figure_s6a_vis_response_raster`.** It is consistent with B, C and the paper, and
its colour bar is in the units the assembled figure already claims.  The
published raw-firing-rate version is still written, as
`figure_s6a_vis_response_raster_as_published`, so the two can be compared.

Note on panel C's test.  The published star comes from a rank-sum test across
recordings (p = 0.0284), while the legend cites a mixed effects model.  Both are
computed and printed here, and both give one star: the model over units gives
p = 0.0174.

Inputs
------
npx-vis-response/npx_vis_response.npz
    The two layer rasters and each unit's video onset response, in both
    quantifications.  Written by ``code/analysis/extract_npx_vis_response.py``.
neuropixel-filmworld/post_minus_pre_stim_activity_vid_component/*.csv
    One csv per recording, one row per unit: the z-scored video onset response
    and the unit's depth relative to the layer 4 boundary.
neuropixel-filmworld/npx_filmworld_waveform_stat.csv
    Spike waveform statistics of the same units in the same row order, used to
    drop narrow-spiking units.

Usage
-----
    uv run --project .. --group lme python -m plotting.figure_s6
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import plot_utils


VIS_RESPONSE_NPZ = config.data_path('npx-vis-response', 'npx_vis_response.npz')
RESPONSE_CSV_FOLDER = config.data_path(
    'neuropixel-filmworld', 'post_minus_pre_stim_activity_vid_component')
WAVEFORM_CSV = config.data_path(
    'neuropixel-filmworld', 'npx_filmworld_waveform_stat.csv')

MIN_TROUGH_TO_PEAK = 0.0004
L23_MAX_DEPTH = 0
L5_MIN_DEPTH = 190

# Colour range of the rasters
ACTIVITY_RANGE = [-1, 1]

# The published figure draws panel A from the raw firing rate; the z-scored
# version is the one consistent with panels B and C, and the one to use.  Each
# entry is the colour bar label and the suffix the panel is written under.
QUANTIFICATIONS = {
    'zscored': ('Response (z-scored)', ''),
    'raw_fr': (r'Response ($\Delta$ spikes/s)', '_as_published'),
}

# Percentiles that set the range of the cumulative histogram
HISTOGRAM_PERCENTILES = (1, 99)
HISTOGRAM_BINS = 50


def load_rasters():
    if not os.path.exists(VIS_RESPONSE_NPZ):
        raise FileNotFoundError(
            '%s not found.\nRun code/analysis/extract_npx_vis_response.py, '
            'or unpack the published data into %s.'
            % (VIS_RESPONSE_NPZ, config.DATA_ROOT))
    with np.load(VIS_RESPONSE_NPZ) as npz:
        return {key: npz[key] for key in npz.files}


def load_per_recording_response():
    """One row per unit, with its layer, for the panel C summary."""
    paths = sorted(glob.glob(os.path.join(RESPONSE_CSV_FOLDER, '*.csv')))
    if not paths:
        raise FileNotFoundError('No csv files found in %s' % RESPONSE_CSV_FOLDER)
    df = pd.concat([pd.read_csv(x) for x in paths])

    # Waveform statistics are stored per recording, one row per unit in the same
    # order as that recording's rows here, and are aligned positionally.
    waveform_df = pd.read_csv(WAVEFORM_CSV)
    parts = []
    for exp_id in np.unique(waveform_df['exp_id']):
        exp_df = df.loc[df['exp_id'] == exp_id].copy()
        exp_df['trough_to_peak'] = waveform_df.loc[
            waveform_df['exp_id'] == exp_id]['trough_to_peak'].values
        parts.append(exp_df)

    df = pd.concat(parts)
    df = df.loc[df['trough_to_peak'] > MIN_TROUGH_TO_PEAK]

    # Units between the two depth windows are left out of both layers
    depth = df['depth'].values
    df['layerType'] = np.select(
        [depth < L23_MAX_DEPTH, depth > L5_MIN_DEPTH],
        ['layer23', 'layer5'],
        default='layer4',
    )

    return df


def plot_panel_a(rasters, quantification, save=True):
    """The two layer rasters, in one of the two quantifications."""
    l23 = rasters['l23_raster_%s' % quantification]
    l5 = rasters['l5_raster_%s' % quantification]
    psth_time = rasters['psth_time']
    colorbar_label, suffix = QUANTIFICATIONS[quantification]

    print('Figure S6A (%s)%s' % (quantification,
                                 '' if suffix else '  <- the one to use'))
    print('  %d L2/3 units, %d L5 units' % (l23.shape[0], l5.shape[0]))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, axs = plt.subplots(2, 1, sharex=True, sharey=False)
        fig.set_size_inches(4, 4)

        image = None
        for ax, raster in [(axs[0], l23), (axs[1], l5)]:
            image = ax.imshow(
                raster,
                extent=[psth_time[0], psth_time[-1], 1, raster.shape[0] + 1],
                vmin=ACTIVITY_RANGE[0], vmax=ACTIVITY_RANGE[1],
                cmap='bwr', aspect='auto',
            )

        cbar_ax = fig.add_axes([1.04, 0.35, 0.04, 0.4])
        cbar = fig.colorbar(image, cbar_ax)
        cbar.set_ticks([ACTIVITY_RANGE[0], 0, ACTIVITY_RANGE[1]])
        cbar.set_label(colorbar_label, size=11)
        cbar.ax.tick_params(length=0)
        cbar.outline.set_visible(False)

        axs[0].set_ylabel('Layer 2/3 somas',
                          color=config.GENOTYPE_COLORS['camkii'], size=11)
        axs[1].set_ylabel('Layer 5 somas',
                          color=config.GENOTYPE_COLORS['rbp4'], size=11)
        axs[1].set_xlabel('Time from visual onset (s)', size=11)
        fig.tight_layout()

    if save:
        config.save_fig(fig, name='figure_s6a_vis_response_raster%s' % suffix,
                        subfolder='figure_s6')

    return fig, axs


def plot_panel_b(rasters, quantification='zscored', save=True):
    """Cumulative histogram of each unit's video onset response."""
    l23 = rasters['l23_response_%s' % quantification]
    l5 = rasters['l5_response_%s' % quantification]

    print('Figure S6B (cumulative histogram, %s)' % quantification)
    print('  N = %d L2/3 units, %d L5 units' % (len(l23), len(l5)))
    print('  mean response %.4f (L2/3), %.4f (L5)' % (np.mean(l23), np.mean(l5)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        # The axis spans the middle 98% of the pooled responses
        pooled = np.concatenate([l23, l5])
        bins = np.linspace(np.percentile(pooled, HISTOGRAM_PERCENTILES[0]),
                           np.percentile(pooled, HISTOGRAM_PERCENTILES[1]),
                           HISTOGRAM_BINS)

        for values, genotype in [(l23, 'camkii'), (l5, 'rbp4')]:
            counts, edges = np.histogram(values, bins=bins)
            ax.plot(edges[1:], np.cumsum(counts / np.sum(counts)),
                    color=config.GENOTYPE_COLORS[genotype])

        ax.set_ylabel('Proportion of cells', size=11)
        ax.set_xlabel('Video onset response (%s)'
                      % ('z-scored' if quantification == 'zscored'
                         else r'$\Delta$ spikes/s'), size=11)
        ax.spines['left'].set_bounds([0, 1])

    if save:
        suffix = '' if quantification == 'zscored' else '_raw_fr'
        config.save_fig(
            fig, name='figure_s6b_vis_response_cumulative_histogram%s' % suffix,
            subfolder='figure_s6')

    return fig, ax


def fit_layer_lme(df):
    """Effect of layer on the video response over units, with a random
    intercept per recording.  Returns None if pymer4 is unavailable."""
    try:
        from pymer4.models import Lmer
    except ImportError:
        print('  pymer4 not installed -- run with --group lme for the model')
        return None

    subset = df.loc[df['layerType'].isin(['layer23', 'layer5'])]
    results = Lmer('post_minus_pre_stim_activity ~ layerType + (1 | exp_id)',
                   data=subset).fit()
    return float(sstats.t.sf(np.abs(results['T-stat'].iloc[1]),
                             results['DF'].iloc[1]) * 2)


def plot_panel_c(df, save=True):
    """Video onset response averaged within each recording, by layer."""
    per_recording = df.loc[df['layerType'].isin(['layer23', 'layer5'])].groupby(
        ['exp_id', 'layerType'])['post_minus_pre_stim_activity'].mean().reset_index()

    layer_2_3_vals = per_recording.loc[
        per_recording['layerType'] == 'layer23']['post_minus_pre_stim_activity'].values
    layer_5_vals = per_recording.loc[
        per_recording['layerType'] == 'layer5']['post_minus_pre_stim_activity'].values

    test_stat, p_val = sstats.ranksums(layer_2_3_vals, layer_5_vals)
    lme_p_val = fit_layer_lme(df)

    print('Figure S6C (video onset response per recording)')
    print('  N = %d L2/3, %d L5 recordings'
          % (len(layer_2_3_vals), len(layer_5_vals)))
    print('  median %.4f (L2/3), %.4f (L5)'
          % (np.median(layer_2_3_vals), np.median(layer_5_vals)))
    print('  rank sum p = %.4f  (%s)  <- the published star'
          % (p_val, plot_utils.p_val_to_stars(p_val)))
    if lme_p_val is not None:
        print('  mixed effects layer p = %.4f  (%s)  <- what the legend cites'
              % (lme_p_val, plot_utils.p_val_to_stars(lme_p_val)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=per_recording,
            group_cond_name='layerType',
            variable_name='post_minus_pre_stim_activity',
            box_colors=[config.GENOTYPE_COLORS['camkii'],
                        config.GENOTYPE_COLORS['rbp4']],
            group_name_order=['layer23', 'layer5'],
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[layer_2_3_vals, layer_5_vals],
            colors=[config.GENOTYPE_COLORS['camkii'],
                    config.GENOTYPE_COLORS['rbp4']],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=0.25, group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xlim([-0.25, 1.1])
        ax.set_xticklabels(['Layer 2/3', 'Layer 5'])
        ax.set_ylabel('Visual onset response (z-scored)', size=11)

    if save:
        config.save_fig(fig, name='figure_s6c_vis_response_boxplot',
                        subfolder='figure_s6')

    return fig, ax, p_val


def main():
    rasters = load_rasters()

    # The z-scored panel A first, since that is the one to use, then the
    # published raw-firing-rate one beside it
    for quantification in QUANTIFICATIONS:
        plot_panel_a(rasters, quantification)

    plot_panel_b(rasters)
    plot_panel_c(load_per_recording_response())


if __name__ == '__main__':
    main()
