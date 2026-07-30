"""
Figure 1C-D: session-level summary of movement correlations in L2/3 vs L5.

(C) Mean absolute Pearson correlation of each neuron's activity with videographic
    motion energy during the spontaneous (gray-screen) period, averaged over all
    cells in a session.  One dot per session.
(D) Proportion of cells in each session positively correlated with movement.

Both panels compare L2/3 (camkii mice) against L5 (rbp4 mice), tested with a
Wilcoxon rank-sum test across sessions.

Inputs
------
single-roi-pixel-movement-corr/.../*.csv
    Per-ROI correlation with motion energy ('CorrWithSpont') and its p-value.
single-roi-pixel-use-coord-zScoredRawSignal-aud-vid-corr/*.csv
    Per-ROI table carrying the depth of each ROI below the cortical surface.
single-roi-noise-level/use_coord/*.csv
    Per-ROI imaging noise level, used to exclude poorly-imaged cells.

Usage
-----
    python -m code.plotting.figure_1cd
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import data_loading as dl
from . import plot_utils


MOVEMENT_CORR_FOLDER = config.data_path(
    'single-roi-pixel-movement-corr', 'zScoredRawSignalWindowed',
    'w_motionEnergy', 'include_baseline', 'useCoord',
)
ROI_DEPTH_FOLDER = config.data_path(
    'single-roi-pixel-use-coord-zScoredRawSignal-aud-vid-corr',
)
NOISE_LEVEL_FOLDER = config.data_path('single-roi-noise-level', 'use_coord')

# Axis label and bracket height for each panel
METRIC_INFO = {
    'absCorrWithSpont': dict(
        panel='C',
        label='Absolute correlation with movement',
        bracket_pos=0.3,
    ),
    'corrWithSpontPos': dict(
        panel='D',
        label='Proportion of positively correlated neurons',
        bracket_pos=1.0,
    ),
}


def load_session_movement_corr():
    """
    Build the per-session dataframe underlying both panels.

    Returns a dataframe with one row per recording session and the columns
    ``absCorrWithSpont`` (panel C) and ``corrWithSpontPos`` (panel D).
    """
    # Per-ROI depth table, and the matching per-ROI noise levels
    roi_df = dl.load_csv_folder(ROI_DEPTH_FOLDER)
    noise_df = dl.load_noise_level_df(NOISE_LEVEL_FOLDER, roi_type='roi-pixel')
    roi_df['Noise'] = noise_df['Noise'].values
    roi_df['f0'] = noise_df['f0'].values

    # Per-ROI correlation with motion energy during the spontaneous period
    movement_df = dl.load_csv_folder(MOVEMENT_CORR_FOLDER, exclude_plane_files=False)

    # The movement-correlation folder can cover more sessions than the depth
    # table; restrict it to the sessions present in both.
    if len(movement_df) > len(roi_df):
        session_index = np.unique(
            roi_df.set_index(['subject', 'exp_date', 'exp_num']).index
        )
        movement_df = movement_df.set_index(['subject', 'exp_date', 'exp_num'])
        movement_df = movement_df.iloc[movement_df.index.isin(session_index)].reset_index()

    roi_df['CorrWithSpont'] = movement_df['CorrWithSpont'].values
    roi_df['absCorrWithSpont'] = np.abs(movement_df['CorrWithSpont'].values)
    roi_df['CorrWithSpontPval'] = movement_df['pVal'].values

    roi_df = dl.add_genotype(roi_df)
    roi_df = dl.apply_noise_threshold(roi_df, config.NOISE_THRESHOLD)
    soma_df = dl.subset_somata_by_depth(roi_df)

    # Panel D metric: is this cell's movement correlation positive?
    soma_df['corrWithSpontPos'] = (soma_df['CorrWithSpont'] > 0).astype(float)

    return dl.group_by_session(
        soma_df, metrics=['absCorrWithSpont', 'corrWithSpontPos', 'CorrWithSpont']
    )


def plot_panel(session_df, metric, save=True):
    """Plot one of the two boxplot panels and run the rank-sum test."""
    info = METRIC_INFO[metric]

    layer_2_3_vals = session_df.loc[session_df['mouseType'] == 'camkii'][metric].values
    layer_5_vals = session_df.loc[session_df['mouseType'] == 'rbp4'][metric].values

    test_stat, p_val = sstats.ranksums(layer_2_3_vals, layer_5_vals)
    print('Figure 1%s (%s)' % (info['panel'], metric))
    print('  rank sum test p = %.6f' % p_val)
    print('  N = %d L2/3 sessions, %d L5 sessions'
          % (len(layer_2_3_vals), len(layer_5_vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        # Boxes are ordered L5 (position 0) then L2/3 (position 1); the x-axis is
        # flipped below so that L2/3 is drawn on the left.
        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='mouseType',
            variable_name=metric,
            box_colors=[config.GENOTYPE_COLORS[g] for g in config.GENOTYPE_ORDER],
            group_name_order=config.GENOTYPE_ORDER,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[layer_5_vals, layer_2_3_vals],
            colors=[config.GENOTYPE_COLORS['rbp4'], config.GENOTYPE_COLORS['camkii']],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=info['bracket_pos'], group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.set_ylim([0, None])
        ax.spines['bottom'].set_bounds([0, 1])
        # Flip so the panel reads Layer 2/3 then Layer 5, left to right
        ax.set_xlim([1.25, -0.25])
        ax.set_xticklabels(['Layer 5', 'Layer 2/3'])
        ax.set_ylabel(info['label'], size=11)
        ax.set_title('p = %.4f' % p_val, size=11)

    if save:
        config.save_fig(
            fig,
            name='figure_1%s_%s' % (info['panel'].lower(), metric),
            subfolder='figure_1',
        )

    return fig, ax, p_val


def main():
    session_df = load_session_movement_corr()
    for metric in METRIC_INFO:
        plot_panel(session_df, metric)


if __name__ == '__main__':
    main()
