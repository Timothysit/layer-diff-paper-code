"""
Figure S3C-F: movement correlation and population coupling in the
electrophysiology recordings.

(C) Mean absolute correlation of each unit with motion energy, averaged within
    each recording, by layer.
(D) The proportion of units positively correlated with movement, by recording.
(E) Cumulative distribution, over every recorded unit, of the ratio between its
    population coupling during stationary and during movement periods.
(F) That ratio summarised per recording.

Layers are cut by the unit's depth relative to the layer 4 boundary rather than
by mouse line, so one probe contributes a value to each layer.

Panels A and B, the example raster and its correlation histogram, are in
figure_s3ab.py.  They are drawn in 1.2 s bins rather than the 0.3 s used here.

Inputs
------
neuropixel-filmworld/movement_corr/time-bin-0p3/*.csv
    One row per unit: its correlation with the first motion SVD during the
    spontaneous period in 0.3 s bins, and its depth.
neuropixel-filmworld/movement-v-non-movement/pop_coupling/*.csv
    Per-unit population coupling during movement and stationary periods, and
    the ratio between them, with a layer label already assigned.

Usage
-----
    uv run --group lme python -m plotting.figure_s3
"""

import glob
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import plot_utils


# Correlations are computed in 0.3 s bins here.  The process parameters in the
# original script point at the 1.2 s folder, but the published panels are the
# 0.3 s ones: they alone give the p values of 0.01 and 0.03 in the legend, and
# the box positions to match.  Ten bin widths from 0.03 s to 3 s were run.
MOVEMENT_CORR_FOLDER = config.data_path(
    'neuropixel-filmworld', 'movement_corr', 'time-bin-0p3')

# Depth relative to the layer 4 boundary, as in Figure S1F
NPX_LAYERS = [
    ('layer2', 'camkii', lambda depth: depth <= 0),
    ('layer5', 'rbp4', lambda depth: depth >= 190),
]
LAYER_COLORS = {layer: genotype for layer, genotype, _ in NPX_LAYERS}

POP_COUPLING_FOLDER = config.data_path(
    'neuropixel-filmworld', 'movement-v-non-movement', 'pop_coupling')

RATIO_METRIC = 'stat_over_movement_pop_coupling'
RATIO_BINS = np.linspace(0, 2, 30)

# The population coupling files carry a layer label already
NPX_LAYERS_POP = [('l23', 'camkii', None), ('l5', 'rbp4', None)]

METRIC_INFO = {
    'meanAbsCorr': dict(
        panel='C',
        label='Absolute movement correlation',
        bracket_pos=0.28,
    ),
    'propPosCorr': dict(
        panel='D',
        label='Proportion of positively\ncorrelated units',
        bracket_pos=0.95,
    ),
}


def load_movement_corr():
    """One row per recording and layer, with both summary metrics."""
    paths = sorted(glob.glob(os.path.join(MOVEMENT_CORR_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (MOVEMENT_CORR_FOLDER, config.DATA_ROOT))

    unit_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    unit_df = unit_df.loc[unit_df['period'] == 'spontaneous']

    rows = []
    for exp_id, per_exp in unit_df.groupby('expID'):
        for layer, _, in_layer in NPX_LAYERS:
            in_this_layer = per_exp.loc[in_layer(per_exp['depth'])]
            if len(in_this_layer) == 0:
                # A probe that reached only one of the two layers contributes
                # nothing here, which is why the counts are 5 and 7 of 8
                continue
            rows.append(dict(
                expID=exp_id,
                layerType=layer,
                meanAbsCorr=np.mean(np.abs(in_this_layer['corr'])),
                propPosCorr=np.mean(in_this_layer['corr'] > 0),
            ))

    session_df = pd.DataFrame(rows).dropna()
    print('%d recordings, %d units in the spontaneous period'
          % (unit_df['expID'].nunique(), len(unit_df)))
    return session_df


def plot_panel_cd(session_df, metric, save=True):
    """Panel C or D: the per-recording metric, by layer."""
    info = METRIC_INFO[metric]
    group_order = [layer for layer, _, _ in NPX_LAYERS]
    values = {layer: session_df.loc[session_df['layerType'] == layer][metric].values
              for layer in group_order}

    _, p_val = sstats.ranksums(values['layer2'], values['layer5'])
    print('Figure S3%s (%s): rank sum p = %.4f' % (info['panel'], metric, p_val))
    for layer in group_order:
        vals = values[layer]
        print('  %s: %.3f +/- %.3f over %d recordings'
              % (layer, np.mean(vals), np.std(vals) / np.sqrt(len(vals)),
                 len(vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='layerType',
            variable_name=metric,
            box_colors=[config.GENOTYPE_COLORS[LAYER_COLORS[layer]]
                        for layer in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[values[layer] for layer in group_order],
            colors=[config.GENOTYPE_COLORS[LAYER_COLORS[layer]]
                    for layer in group_order],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=info['bracket_pos'], group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.set_xticklabels(['L2/3', 'L5'])
        ax.set_ylabel(info['label'], size=11)
        ax.set_ylim([0, None])

    if save:
        config.save_fig(fig, name='figure_s3%s_npx_%s_boxplot'
                                  % (info['panel'].lower(), metric),
                        subfolder='figure_s3')

    return fig


def load_pop_coupling():
    """Per-unit population coupling ratio between stationary and movement."""
    paths = sorted(glob.glob(os.path.join(POP_COUPLING_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (POP_COUPLING_FOLDER, config.DATA_ROOT))

    unit_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    unit_df = unit_df.loc[unit_df['layer'].isin(['l23', 'l5'])].dropna()
    print('population coupling: %d units over %d recordings'
          % (len(unit_df), unit_df['exp_id'].nunique()))
    return unit_df


def plot_panel_e(unit_df, save=True):
    """Panel E: the cumulative distribution of the ratio, over units."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        for layer, genotype, _ in NPX_LAYERS_POP:
            values = unit_df.loc[unit_df['layer'] == layer][RATIO_METRIC].values
            counts, _ = np.histogram(values, bins=RATIO_BINS, density=True)
            ax.plot(RATIO_BINS[1:], np.cumsum(counts) / np.sum(counts),
                    color=config.GENOTYPE_COLORS[genotype])
            print('Figure S3E %s: %d units, median ratio %.3f'
                  % (layer, len(values), np.median(values)))

        ax.axvline(1, linestyle='--', color='gray', zorder=-1)
        ax.set_xlabel('Stationary / movement \n population coupling', size=11)
        ax.set_ylabel('Cumulative proportion \n of cells', size=11)

    if save:
        config.save_fig(fig, name='figure_s3e_npx_pop_coupling_cumulative',
                        subfolder='figure_s3')

    return fig


def lmer_layer_pvalue(unit_df):
    """
    p-value for the layer difference, from a mixed effects model over units with
    a random intercept per recording, as the legend reports.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so panel F falls back to statsmodels '
            'MixedLM. The paper reports the lme4 fit; install it with '
            '`uv sync --group lme`.')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('%s ~ layer' % RATIO_METRIC, unit_df,
                            groups=unit_df['exp_id']).fit()
        return model.pvalues.iloc[1], 'statsmodels MixedLM'

    model_fit = Lmer('%s ~ layer + (1 | exp_id)' % RATIO_METRIC,
                     data=unit_df).fit()
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[1]),
                        model_fit['DF'].iloc[1]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel_f(unit_df, save=True):
    """Panel F: the ratio by layer, boxes over units and dots per recording."""
    group_order = [layer for layer, _, _ in NPX_LAYERS_POP]
    colors = {layer: config.GENOTYPE_COLORS[genotype]
              for layer, genotype, _ in NPX_LAYERS_POP}

    p_val, method = lmer_layer_pvalue(unit_df)
    print('Figure S3F: layer difference p = %.4f (%s)' % (p_val, method))

    # The boxes summarise every unit; the dots are one per recording
    per_exp = {layer: unit_df.loc[unit_df['layer'] == layer]
               .groupby('exp_id')[RATIO_METRIC].mean().values
               for layer in group_order}
    for layer in group_order:
        print('  %s: %d units, %d recordings, median ratio %.3f'
              % (layer, (unit_df['layer'] == layer).sum(), len(per_exp[layer]),
                 np.median(unit_df.loc[unit_df['layer'] == layer][RATIO_METRIC])))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=unit_df,
            group_cond_name='layer',
            variable_name=RATIO_METRIC,
            box_colors=[colors[layer] for layer in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[per_exp[layer] for layer in group_order],
            colors=['black', 'black'],
            group_pos=(0, 1),
            orientation='vertical',
        )

        ax.axhline(1, linestyle='--', color='gray', zorder=-2, lw=1.5)
        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=2.2, group_pos=(0, 1),
            tick_length=0.05, text_offset=0.02, orientation='vertical',
        )

        ax.set_xticklabels(['L2/3', 'L5'])
        ax.set_ylabel('Stationary / movement \n population coupling', size=11)

    if save:
        config.save_fig(fig, name='figure_s3f_npx_pop_coupling_boxplot',
                        subfolder='figure_s3')

    return fig


def main():
    session_df = load_movement_corr()
    for metric in METRIC_INFO:
        plot_panel_cd(session_df, metric)

    unit_df = load_pop_coupling()
    plot_panel_e(unit_df)
    plot_panel_f(unit_df)


if __name__ == '__main__':
    main()
