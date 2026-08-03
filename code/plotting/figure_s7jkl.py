"""
Figure S7J-L: does the noise threshold decide the layer results?

Every cell-level comparison in the paper keeps only ROIs below a noise level of
25%, and L2/3 and L5 somata do not have the same noise distribution.  These
panels ask whether that threshold is what produces the layer differences: each
metric is averaged within eight noise bins, separately for each mouse, and the
layer effect is refitted with noise level in the model.  If the two colours stay
apart across the whole noise axis, the threshold is not the explanation.

(J) Spontaneous movement correlation against noise level.  L5 stays above L2/3
    at every noise level; the layer term survives at p = 0.019.
(K) Visual response, relative to baseline, against noise level.  L2/3 stays
    above L5; p = 0.015.
(L) Sound response correlation against noise level.  The layers do not separate;
    p = 0.147, which is the two-photon null the paper reports for sounds.

The gray band marks the 0-25% noise range that the cell-level comparisons of
Figures 1, 4 and S7I actually use.

The p-value on each panel is the **layer** term of a mixed effects model
``metric ~ mouseType + Noise + (1 | subject)``, not the noise term -- it asks
whether the layers differ once noise level is accounted for.  These panels need
the `lme` dependency group:

    uv run --project .. --group lme python -m plotting.figure_s7jkl

Note on panel K's inputs.  J and L are built by aligning the sound and movement
tables onto the noise levels positionally, the way the rest of the repository
does; K comes from its own folder, joined to the `use_coord` noise levels on
session, plane and cell, and needs no depth window because that folder is
already restricted to somata.

Inputs
------
single-roi-pixel-zScoredRawSignal-aud-vid-corr/*.csv
    One row per ROI: its sound response correlation and depth (panels J, L).
single-roi-pixel-movement-corr/.../include_baseline/*.csv
    One row per ROI: its correlation with motion energy during the spontaneous
    period (panel J).
single-roi-noise-level/*roi-pixel_noise_level.csv
    Per-ROI imaging noise level for those two (panels J, L).
video-response-pos-vs-neg/vis-component/use_coord/*.csv
    One row per ROI per video: its visual response relative to baseline
    (panel K).
single-roi-noise-level/use_coord/*.csv
    Per-ROI imaging noise level for panel K.

Usage
-----
    uv run --project .. --group lme python -m plotting.figure_s7jkl
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import data_loading as dl


AUD_VID_CORR_FOLDER = config.data_path(
    'single-roi-pixel-zScoredRawSignal-aud-vid-corr')
MOVEMENT_CORR_FOLDER = config.data_path(
    'single-roi-pixel-movement-corr', 'zScoredRawSignalWindowed',
    'w_motionEnergy', 'include_baseline')
NOISE_FOLDER = config.data_path('single-roi-noise-level')
VIS_RESPONSE_FOLDER = config.data_path(
    'video-response-pos-vs-neg', 'vis-component', 'use_coord')
VIS_NOISE_FOLDER = config.data_path('single-roi-noise-level', 'use_coord')

# The mice drawn, one line each
ALL_MICE = ['TS020', 'TS022', 'TS023', 'TS034', 'TS026', 'TS027', 'TS021',
            'TS032', 'TS035', 'TS037']

# Noise axis: eight equal bins over the full range, and the range the paper's
# cell-level comparisons actually use
NUM_NOISE_BINS = 8
MAX_NOISE = 100
SELECTED_NOISE_RANGE = [0, 25]

PANELS = {
    'J': dict(metric='CorrWithSpont', label='Spontaneous\nmovement correlation'),
    'K': dict(metric='post_minus_pre_stim_diff', label='Video response (z-scored)'),
    'L': dict(metric='aud_corr', label='Audio correlation'),
}


def load_movement_and_sound():
    """Per-ROI sound response and movement correlation, with noise level."""
    roi_df = dl.load_csv_folder(AUD_VID_CORR_FOLDER)
    noise_df = dl.load_noise_level_df(NOISE_FOLDER, roi_type='roi-pixel')
    roi_df['Noise'] = noise_df['Noise'].values

    movement_df = dl.load_csv_folder(MOVEMENT_CORR_FOLDER,
                                     exclude_plane_files=False)
    # The movement folder can cover more sessions than the sound one
    if len(movement_df) > len(roi_df):
        session_index = np.unique(
            roi_df.set_index(['subject', 'exp_date', 'exp_num']).index)
        movement_df = movement_df.set_index(['subject', 'exp_date', 'exp_num'])
        movement_df = movement_df.iloc[
            movement_df.index.isin(session_index)].reset_index()
    roi_df['CorrWithSpont'] = movement_df['CorrWithSpont'].values

    return dl.add_genotype(roi_df)


def load_vis_response():
    """Per-ROI visual response, with noise level, already restricted to somata."""
    paths = sorted(glob.glob(os.path.join(VIS_RESPONSE_FOLDER, '*.csv')))
    if not paths:
        raise FileNotFoundError('No csv files found in %s' % VIS_RESPONSE_FOLDER)
    response_df = pd.concat([pd.read_csv(x) for x in paths])

    # Cells whose response is exactly zero were not measured
    response_df = response_df.loc[response_df['post_minus_pre_stim_diff'] != 0]

    keys = ['subject', 'exp_date', 'exp_num', 'Plane', 'Cell']
    cell_df = response_df.groupby(keys).mean(
        numeric_only=True).reset_index().set_index(keys)

    noise_df = dl.load_noise_level_df(VIS_NOISE_FOLDER, roi_type='roi-pixel').copy()
    noise_df['Cell'] = noise_df['Unit']
    noise_df = noise_df.set_index(keys)
    cell_df['Noise'] = noise_df.loc[cell_df.index]['Noise']

    return dl.add_genotype(cell_df.reset_index())


def select_somata(df, apply_depth_window=True):
    """The somata of each layer, at any noise level the fit accepts."""
    if apply_depth_window:
        df = dl.subset_somata_by_depth(df)
    return df.loc[(df['Noise'] >= 0) & (df['Noise'] <= MAX_NOISE)]


def fit_layer_lme(df, metric):
    """
    Layer term of ``metric ~ mouseType + Noise + (1 | subject)``, i.e. whether
    the layers differ once noise level is in the model.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        print('  pymer4 not installed -- run with --group lme for the p-value')
        return None

    results = Lmer('%s ~ mouseType + Noise + (1 | subject)' % metric,
                   data=df).fit()
    return float(sstats.t.sf(np.abs(results['T-stat'].iloc[1]),
                             results['DF'].iloc[1]) * 2)


def binned_metric_per_mouse(df, metric, noise_bins):
    """Each mouse's metric averaged within each noise bin."""
    per_mouse = {}
    for mouse in ALL_MICE:
        mouse_df = df.loc[df['subject'] == mouse]
        if len(mouse_df) == 0:
            continue
        means = np.full(len(noise_bins) - 1, np.nan)
        for i in range(len(noise_bins) - 1):
            in_bin = mouse_df.loc[(mouse_df['Noise'] >= noise_bins[i])
                                  & (mouse_df['Noise'] < noise_bins[i + 1])]
            if len(in_bin):
                means[i] = np.mean(in_bin[metric])
        per_mouse[mouse] = means
    return per_mouse


def plot_panel(soma_df, panel, save=True):
    """One metric against noise level, one line per mouse."""
    info = PANELS[panel]
    metric = info['metric']

    noise_bins = np.linspace(0, MAX_NOISE, NUM_NOISE_BINS + 1)
    bin_centres = (noise_bins[:-1] + noise_bins[1:]) / 2
    per_mouse = binned_metric_per_mouse(soma_df, metric, noise_bins)

    p_val = fit_layer_lme(soma_df, metric)
    print('Figure S7%s (%s)' % (panel, metric))
    print('  %d cells from %d mice' % (len(soma_df), len(per_mouse)))
    if p_val is not None:
        print('  mixed effects layer term p = %.4f' % p_val)

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        for mouse, means in per_mouse.items():
            genotype = config.SUBJECT_TO_GENOTYPE[mouse]
            ax.plot(bin_centres, means, color=config.GENOTYPE_COLORS[genotype])

        # The range the paper's cell-level comparisons keep
        ax.axvspan(*SELECTED_NOISE_RANGE, color='gray', lw=0, alpha=0.3)

        ax.set_xlabel('Noise (%)', size=11)
        ax.set_ylabel(info['label'], size=11)
        ax.text(0.95, 0.9, 'L5', size=11, ha='right', transform=ax.transAxes,
                color=config.GENOTYPE_COLORS['rbp4'])
        ax.text(0.95, 0.85, 'L2/3', size=11, ha='right', transform=ax.transAxes,
                color=config.GENOTYPE_COLORS['camkii'])

        if p_val is not None:
            text = (r'$p < 0.01$' if p_val < 0.01 else r'$p = %.3f$' % p_val)
            ax.text(0.85, 0.025, text, ha='center', size=11,
                    transform=ax.transAxes)

    if save:
        config.save_fig(fig, name='figure_s7%s_noise_vs_%s'
                        % (panel.lower(), metric), subfolder='figure_s7')

    return fig, ax, p_val


def main():
    movement_and_sound = select_somata(load_movement_and_sound())
    for panel in ['J', 'L']:
        plot_panel(movement_and_sound, panel)

    # The visual response folder is already restricted to somata
    plot_panel(select_somata(load_vis_response(), apply_depth_window=False), 'K')


if __name__ == '__main__':
    main()
