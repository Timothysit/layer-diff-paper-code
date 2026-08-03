"""
Figure S1: testing neurons for significant movement correlation with the
linear-shift test.

A neuron's activity is correlated with motion energy at a range of time shifts.
Correlation at zero shift is called significant when it falls outside the
central 95% of the correlations obtained at the other shifts, which controls for
the slow autocorrelation of both signals.

(A) Every L2/3 neuron's correlation as a function of time shift, sorted by its
    correlation at zero shift.
(B) The same for L5.
(C) Correlations at zero shift for all L2/3 neurons, with the significant ones
    drawn solid over the full distribution.
(D) The same for L5.
(E) The proportion of significantly correlated neurons whose correlation is
    positive, per session.
(F) The same for the Neuropixels recordings, where the two layers are separated
    by recording depth rather than by mouse line, so one recording contributes a
    value to each layer.

Inputs
------
movement-corr-w-shift/two-photon/*.csv
    One row per neuron: its correlation with motion energy at zero shift, and
    the percentile that correlation sits at within its own shift distribution.
movement-corr-w-shift/two-photon/shift-corrs/*.npz
    The full correlation-by-shift matrix behind panels A and B.
neuropixel-filmworld/movement_corr/shift-test/*.csv
    The same per-neuron table for the Neuropixels recordings, carrying each
    unit's depth in place of a layer label.

Usage
-----
    python -m plotting.figure_s1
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


SHIFT_FOLDER = config.data_path('movement-corr-w-shift', 'two-photon')
SHIFT_CORRS_FOLDER = os.path.join(SHIFT_FOLDER, 'shift-corrs')

# A correlation counts as significant when it falls outside the central 95% of
# the correlations obtained at the other shifts
UPPER_PERCENTILE, LOWER_PERCENTILE = 97.5, 2.5

CORR_BINS = np.linspace(-0.5, 1, 200)
HEATMAP_VRANGE = (-0.3, 0.3)

# The jitter on the dots of panel E is random; seeding it keeps the panel stable
# between runs.  The notebook defines a seed but never applies it.
SCATTER_SEED = 1
SCATTER_SPREAD = 0.02

PANEL_CD = {'camkii': 'C', 'rbp4': 'D'}

NPX_FOLDER = config.data_path('neuropixel-filmworld', 'movement_corr',
                              'shift-test')

# In the Neuropixels recordings layer comes from the unit's depth relative to
# the layer 4 boundary rather than from the mouse line, so a single probe
# contributes units to both layers
NPX_LAYERS = [
    ('l23', 'camkii', lambda depth: depth <= 0),
    ('l5', 'rbp4', lambda depth: depth >= 190),
]


def load_shift_corrs():
    """
    The correlation-by-shift matrix of every neuron, grouped by layer.

    Returns the matrices sorted by each neuron's correlation at zero shift, and
    the shift axis in seconds.
    """
    paths = sorted(glob.glob(os.path.join(SHIFT_CORRS_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No npz files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (SHIFT_CORRS_FOLDER, config.DATA_ROOT))

    corrs = {genotype: [] for genotype in config.GENOTYPE_ORDER}
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            corrs[str(data['mouse_type'])].append(data['corr_vals_per_shift'])
            shift_vals = data['shift_vals']
            resample_time_bin = data['resample_time_bin']

    shift_time = shift_vals * resample_time_bin
    zero_shift = int(np.where(shift_vals == 0)[0][0])

    sorted_corrs = {}
    for genotype, per_session in corrs.items():
        stacked = np.concatenate(per_session, axis=0)
        # Most correlated at the top, which is how the panel reads
        order = np.argsort(stacked[:, zero_shift])[::-1]
        sorted_corrs[genotype] = stacked[order]
        print('%s: %d neurons over %d shifts'
              % (config.GENOTYPE_TO_LAYER[genotype], *stacked.shape))

    return sorted_corrs, shift_time


def load_movement_corr():
    """
    Per-neuron correlations with their significance, and the per-session
    proportion of significant neurons that are positively correlated.
    """
    paths = sorted(glob.glob(os.path.join(SHIFT_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (SHIFT_FOLDER, config.DATA_ROOT))

    cell_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    significant = cell_df.loc[
        (cell_df['movementCorrPercentile'] >= UPPER_PERCENTILE)
        | (cell_df['movementCorrPercentile'] <= LOWER_PERCENTILE)].copy()
    significant['posMovementCorr'] = (significant['movementCorr'] > 0).astype(float)

    session_df = significant.groupby(
        ['subject', 'exp_date', 'exp_num'])['posMovementCorr'].mean().reset_index()
    session_df['mouseType'] = [config.SUBJECT_TO_GENOTYPE[subject]
                               for subject in session_df['subject']]

    for genotype in config.GENOTYPE_ORDER:
        n_all = (cell_df['mouseType'] == genotype).sum()
        n_sig = (significant['mouseType'] == genotype).sum()
        print('%s: %d neurons, %d significant (%.1f%%)'
              % (config.GENOTYPE_TO_LAYER[genotype], n_all, n_sig,
                 n_sig / n_all * 100))

    return cell_df, significant, session_df


def plot_panels_ab(sorted_corrs, shift_time, save=True):
    """Panels A and B: correlation against time shift, one row per neuron."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, 2)
        fig.set_size_inches(9, 4)

        for ax, genotype in zip(axs, ['camkii', 'rbp4']):
            corrs = sorted_corrs[genotype]
            image = ax.imshow(
                corrs, aspect='auto',
                vmin=HEATMAP_VRANGE[0], vmax=HEATMAP_VRANGE[1], cmap='bwr',
                extent=[shift_time[0], shift_time[-1], 1, len(corrs) + 1])
            ax.set_title('%s neurons' % config.GENOTYPE_TO_LAYER[genotype]
                         .replace('Layer ', 'L'),
                         color=config.GENOTYPE_COLORS[genotype], size=11)
            ax.set_yticks([1, 5000, 10000])
            ax.tick_params(axis='y', rotation=90)

        axs[0].set_ylabel('Neuron # (sorted by 0-lag correlation)', size=11)
        axs[0].set_xlabel('Time shift (s)', size=11)

        cbar_ax = fig.add_axes([0.94, 0.3, 0.02, 0.4])
        cbar = fig.colorbar(image, cbar_ax)
        cbar.set_label('Movement correlation', size=11)
        cbar.ax.tick_params(length=0)
        cbar.outline.set_visible(False)

    if save:
        config.save_fig(fig, name='figure_s1ab_shift_test_heatmap',
                        subfolder='figure_s1')

    return fig


def plot_panel_cd(cell_df, significant, genotype, save=True):
    """Panel C or D: the correlation distribution, significant cells solid."""
    panel = PANEL_CD[genotype]
    color = config.GENOTYPE_COLORS[genotype]

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 3)

        all_corr = cell_df.loc[cell_df['mouseType'] == genotype]['movementCorr']
        sig_corr = significant.loc[significant['mouseType'] == genotype]['movementCorr']
        ax.hist(all_corr.values, bins=CORR_BINS, color=color, lw=0, alpha=0.3)
        ax.hist(sig_corr.values, bins=CORR_BINS, color=color, lw=0, alpha=1)

        ax.text(0.6, 0.87, 'Not Significant', color=color, alpha=0.3,
                transform=ax.transAxes, size=11)
        ax.text(0.6, 0.8, 'Significant', color=color, alpha=1,
                transform=ax.transAxes, size=11)

        ax.set_ylabel('Number of cells', size=11)
        ax.set_xlabel('Movement correlation', size=11)
        ax.set_xlim([-0.4, 0.6])

        print('Figure S1%s %s: median correlation %.4f, significant %.4f'
              % (panel, config.GENOTYPE_TO_LAYER[genotype],
                 np.median(all_corr), np.median(sig_corr)))

    if save:
        config.save_fig(fig, name='figure_s1%s_%s_corr_histogram'
                                  % (panel.lower(), genotype),
                        subfolder='figure_s1')

    return fig


def plot_panel_e(session_df, save=True):
    """Panel E: the proportion of significant neurons that are positive."""
    group_order = ['camkii', 'rbp4']
    values = {genotype: session_df.loc[session_df['mouseType'] == genotype]
              ['posMovementCorr'].values for genotype in group_order}

    _, p_val = sstats.ranksums(values['camkii'], values['rbp4'])
    print('Figure S1E: rank sum p = %.6f' % p_val)
    for genotype in group_order:
        vals = values[genotype]
        print('  %s: %.2f +/- %.2f over %d sessions'
              % (config.GENOTYPE_TO_LAYER[genotype], np.mean(vals),
                 np.std(vals) / np.sqrt(len(vals)), len(vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='mouseType',
            variable_name='posMovementCorr',
            box_colors=[config.GENOTYPE_COLORS[g] for g in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        # Dots are jittered so that sessions with equal proportions stay visible
        rng = np.random.default_rng(SCATTER_SEED)
        for position, genotype in enumerate(group_order):
            vals = values[genotype]
            ax.scatter(rng.normal(position, SCATTER_SPREAD, len(vals)), vals,
                       s=8, lw=1, color=config.GENOTYPE_COLORS[genotype],
                       edgecolor='black', zorder=10)

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=1.04, group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xlim([-0.25, 1.5])
        ax.set_xticklabels(['Layer 2/3', 'Layer 5'])
        ax.set_ylabel('Proportion of positively correlated neurons', size=11)

    if save:
        config.save_fig(fig, name='figure_s1e_prop_positive_boxplot',
                        subfolder='figure_s1')

    return fig


def load_npx_shift():
    """
    Per-recording, per-layer proportion of significant units that are positive.

    Layers are cut by depth, so most probes contribute a value to both.
    """
    paths = sorted(glob.glob(os.path.join(NPX_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (NPX_FOLDER, config.DATA_ROOT))

    unit_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    per_layer = []
    for layer, _, in_layer in NPX_LAYERS:
        subset = unit_df.loc[in_layer(unit_df['depth'])].copy()
        subset['layer'] = layer
        per_layer.append(subset)
    layered = pd.concat(per_layer, ignore_index=True)

    significant = layered.loc[
        (layered['movementCorrPercentile'] >= UPPER_PERCENTILE)
        | (layered['movementCorrPercentile'] <= LOWER_PERCENTILE)].copy()
    significant['posMovementCorr'] = (significant['movementCorr'] > 0).astype(float)

    session_df = significant.groupby(
        ['expID', 'layer'])['posMovementCorr'].mean().reset_index()

    print('Neuropixels: %d recordings, %d units, %d in a layer, %d significant'
          % (unit_df['expID'].nunique(), len(unit_df), len(layered),
             len(significant)))
    return session_df


def lmer_layer_pvalue(session_df):
    """
    p-value for the layer difference, from a mixed effects model with a random
    intercept per recording, as the figure legend reports.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so panel F falls back to statsmodels '
            'MixedLM. The paper reports the lme4 fit; install it with '
            '`uv sync --group lme`.')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('posMovementCorr ~ layer', session_df,
                            groups=session_df['expID']).fit()
        return model.pvalues.iloc[1], 'statsmodels MixedLM'

    model_fit = Lmer('posMovementCorr ~ layer + (1 | expID)',
                     data=session_df).fit()
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[1]),
                        model_fit['DF'].iloc[1]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel_f(session_df, save=True):
    """Panel F: the Neuropixels version of panel E."""
    group_order = [layer for layer, _, _ in NPX_LAYERS]
    colors = {layer: config.GENOTYPE_COLORS[genotype]
              for layer, genotype, _ in NPX_LAYERS}
    values = {layer: session_df.loc[session_df['layer'] == layer]
              ['posMovementCorr'].values for layer in group_order}

    p_val, method = lmer_layer_pvalue(session_df)
    print('Figure S1F: layer difference p = %.4f (%s)' % (p_val, method))
    for layer in group_order:
        vals = values[layer]
        print('  %s: %.2f +/- %.2f over %d recordings'
              % (layer, np.mean(vals), np.std(vals) / np.sqrt(len(vals)),
                 len(vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='layer',
            variable_name='posMovementCorr',
            box_colors=[colors[layer] for layer in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        rng = np.random.default_rng(SCATTER_SEED)
        for position, layer in enumerate(group_order):
            vals = values[layer]
            ax.scatter(rng.normal(position, SCATTER_SPREAD, len(vals)), vals,
                       s=8, lw=1, color=colors[layer], edgecolor='black',
                       zorder=10)

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=1.04, group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xlim([-0.25, 1.5])
        ax.set_xticklabels(['Layer 2/3', 'Layer 5'])
        ax.set_ylabel('Proportion of positively correlated neurons', size=11)

    if save:
        config.save_fig(fig, name='figure_s1f_npx_prop_positive_boxplot',
                        subfolder='figure_s1')

    return fig


def main():
    cell_df, significant, session_df = load_movement_corr()
    for genotype in ['camkii', 'rbp4']:
        plot_panel_cd(cell_df, significant, genotype)
    plot_panel_e(session_df)

    plot_panel_f(load_npx_shift())

    sorted_corrs, shift_time = load_shift_corrs()
    plot_panels_ab(sorted_corrs, shift_time)


if __name__ == '__main__':
    main()
