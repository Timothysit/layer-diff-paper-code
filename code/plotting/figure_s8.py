"""
Figure S8: firing rate against the metrics the paper reports, in the ephys data.

L5 units fire faster than L2/3 units, so every layer difference in the paper
invites the question of whether firing rate alone explains it.  Each panel here
plots one of those metrics against each unit's own spontaneous firing rate: if
the layers still separate at matched rates, rate is not the explanation.

(A) Firing rate during movement against firing rate during stationary periods,
    one small dot per unit and one large dot per layer.
(B) How many cells each recording contributed, in electrophysiology and in
    imaging.  Large dots are medians, bars the standard error over recordings.
(C) Absolute correlation with movement against firing rate.  Units of each
    recording are split into five equally populated rate bins; thin lines are
    recordings and the thick line their mean.
(D) The same for the proportion of units positively correlated with movement.
(E) Absolute correlation with movement against the bin width used to compute it.
(F) The same for the proportion positively correlated.
(G) Visual response relative to the pre-stimulus baseline, against firing rate.
(H) The same for the proportion of units whose response is positive.
(I) The same for the ratio of the rate during video to the rate during blanks.
(J) Stimulus-related variance against the bin width used to quantify it.
    Negative values mean the stimulus-related variance sits below noise.

Layers here are cut by depth relative to the layer 4 boundary, as in Figure S3,
so units between the two windows are left out.

Inputs
------
ephys-firing-rate/ephys_unit_metrics.csv
    One row per unit: its firing rate in each behavioural state, its correlation
    with movement, and its several video responses.  Written by
    ``code/analysis/extract_ephys_firing_rate_table.py``.
ephys-firing-rate/ephys_movement_corr_per_time_bin.csv
    The same correlation at each of seven bin widths, for panels E and F.
ephys-firing-rate/twop_cell_counts.csv
    Cells per two-photon session, for the right-hand half of panel B.
ephys_stimRelatedVariance/*.csv
    One csv per recording, one row per unit per bin width: the stimulus-related
    and stimulus-independent variance, for panel J.

Usage
-----
    python -m plotting.figure_s8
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


FIRING_RATE_FOLDER = config.data_path('ephys-firing-rate')
STIM_VARIANCE_FOLDER = config.data_path('ephys_stimRelatedVariance')

UNIT_TABLE = 'ephys_unit_metrics.csv'
TIME_BIN_TABLE = 'ephys_movement_corr_per_time_bin.csv'
TWOP_COUNT_TABLE = 'twop_cell_counts.csv'

# The ephys layer labels, and the mouse line whose colour stands for each
LAYER_TO_GENOTYPE = {'L2': 'camkii', 'L5': 'rbp4'}
LAYER_ORDER = ['L2', 'L5']
LAYER_NAMES = {'L2': 'Layer 2/3', 'L5': 'Layer 5'}

FIRING_RATE = 'fr_during_stationary'
FIRING_RATE_LABEL = 'Firing rate during \nstationary period (spks/s)'

# Panels C, D, G, H and I: five equally populated firing-rate bins within each
# recording, then five more over the resulting bin midpoints across recordings
N_RATE_BINS = 5

# The metric of each of those panels, and its axis label
RATE_PANELS = [
    ('C', 'abs_corr_with_movement', 'Absolute correlation \n with movement'),
    ('D', 'corr_with_movement_pos', 'Signed movement \n correlation > 0'),
    ('G', 'fr_scaled', 'Visual response \n (relative to baseline)'),
    ('H', 'fr_scaled_pos', 'Signed visual response > 0'),
    ('I', 'fr_video_over_novideo', 'Video / No video response'),
]

# Panels E and F: the metric of each and its axis label
TIME_BIN_PANELS = [
    ('E', 'abs_corr_with_movement', 'Absolute correlation \n with movement'),
    ('F', 'pos_corr', 'Correlation with movement > 0'),
]

STIM_VARIANCE_METRIC = 'stim_related_variance'

RATE_TICKS = [0.1, 1, 10, 100]

SMALL_DOT = 3
BIG_DOT = 20
THIN_LW = 0.5
THICK_LW = 2
FAINT = 0.4


def load_unit_metrics(folder=None):
    """Per-unit metrics, with the derived columns the panels plot."""
    folder = folder or FIRING_RATE_FOLDER
    path = os.path.join(folder, UNIT_TABLE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            'No unit table at %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or rebuild it with '
            'code/analysis/extract_ephys_firing_rate_table.py'
            % (path, config.DATA_ROOT))

    df = pd.read_csv(path)
    df['abs_corr_with_movement'] = np.abs(df['corr_with_movement'])
    df['corr_with_movement_pos'] = (df['corr_with_movement'] > 0).astype(float)
    df['fr_scaled_pos'] = (df['fr_scaled'] > 0).astype(float)
    df['fr_video_over_novideo'] = df['fr_during_video'] / df['fr_during_no_video']

    subset = df.loc[df['layer'].isin(LAYER_ORDER)]
    print('Loaded %d units over %d recordings (%s)'
          % (len(subset), subset['exp'].nunique(),
             ', '.join('%d %s' % (n, LAYER_NAMES[layer]) for layer, n
                       in subset.groupby('layer').size().items())))
    return subset


def load_time_bin_metrics(folder=None):
    """Per-unit correlation with movement at each bin width."""
    folder = folder or FIRING_RATE_FOLDER
    path = os.path.join(folder, TIME_BIN_TABLE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            'No time-bin table at %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or rebuild it with '
            'code/analysis/extract_ephys_firing_rate_table.py'
            % (path, config.DATA_ROOT))

    df = pd.read_csv(path)
    df['abs_corr_with_movement'] = np.abs(df['corr_with_movement'])
    df['pos_corr'] = (df['corr_with_movement'] > 0).astype(float)
    return df.loc[df['layer'].isin(LAYER_ORDER)]


def load_stim_variance(folder=None):
    """Stimulus-related variance per unit per bin width, for panel J."""
    folder = folder or STIM_VARIANCE_FOLDER
    paths = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))

    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    return df.loc[df['layer'].isin(LAYER_ORDER)]


def lmer_pvalues(df, metric, predictor=None):
    """
    p-values for the layer term, and for a second predictor where there is one,
    of a mixed effects model with a random intercept per recording.

    Uses lme4 through pymer4, which is what the original analysis used.  That
    needs R with lme4 and a working rpy2; if it is unavailable this falls back
    to statsmodels and says so, since the two fits do not give identical
    p-values.  Returns ``None`` in place of the predictor's p-value when the
    model has only the layer term.
    """
    columns = {metric: 'metric'}
    terms = ['layer']
    if predictor is not None:
        columns[predictor] = 'predictor'
        terms.append('predictor')

    fit_df = df.rename(columns=columns)
    fit_df = fit_df[['metric', 'layer', 'exp']
                    + (['predictor'] if predictor is not None else [])].dropna()
    formula = 'metric ~ %s' % ' + '.join(terms)

    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so the mixed effects models fall back to '
            'statsmodels MixedLM. The paper reports the lme4 fit; install it '
            'with `uv sync --group lme` (needs R with lme4, and R development '
            'headers for rpy2 to build).')
        import statsmodels.formula.api as smf

        model = smf.mixedlm(formula, fit_df, groups=fit_df['exp']).fit()
        return (model.pvalues['layer[T.L5]'],
                model.pvalues['predictor'] if predictor is not None else None,
                'statsmodels MixedLM')

    model_fit = Lmer('%s + (1 | exp)' % formula, data=fit_df).fit()
    # Two-sided t-tests on each fixed effect, with lme4's Satterthwaite dof
    p_vals = [sstats.t.sf(np.abs(model_fit['T-stat'].iloc[i]),
                          model_fit['DF'].iloc[i]) * 2
              for i in range(1, len(terms) + 1)]
    return (p_vals[0], p_vals[1] if predictor is not None else None,
            'lme4 via pymer4')


def binned_by_rate(df, metric):
    """
    Average ``metric`` in five equally populated firing-rate bins.

    Each recording is binned on its own, which is what the thin lines show, and
    the bin midpoints of all recordings are then binned again to give the thick
    line.  Binning within a recording first keeps a recording with many units
    from dominating the mean.
    """
    per_exp = []
    # Each layer of each recording is binned on its own, since the two are
    # separate populations recorded on the same probe
    for (exp, layer), exp_df in df.groupby(['exp', 'layer']):
        exp_df = exp_df.dropna(subset=[metric, FIRING_RATE])
        if len(exp_df) < N_RATE_BINS:
            continue
        bins = pd.qcut(exp_df[FIRING_RATE], q=N_RATE_BINS, duplicates='drop')
        midpoints = [(interval.left + interval.right) / 2
                     for interval in bins.cat.categories]
        per_exp.append(pd.DataFrame({
            'fr_bin_midpoint': midpoints,
            metric: exp_df.groupby(bins, observed=True)[metric].mean().values,
            'exp': exp,
            'layer': layer,
        }))

    per_exp = pd.concat(per_exp, ignore_index=True)

    layer_means = {}
    for layer, layer_df in per_exp.groupby('layer'):
        bins = pd.qcut(layer_df['fr_bin_midpoint'], q=N_RATE_BINS,
                       duplicates='drop')
        midpoints = [(interval.left + interval.right) / 2
                     for interval in bins.cat.categories]
        layer_means[layer] = (
            np.array(midpoints),
            layer_df.groupby(bins, observed=True)[metric].mean().values)

    return per_exp, layer_means


def plot_panel_a(unit_df, save=True):
    """Panel A: movement against stationary firing rate, one dot per unit."""
    for layer in LAYER_ORDER:
        subset = unit_df.loc[unit_df['layer'] == layer]
        print('Figure S8A %s: %.2f spks/s stationary, %.2f during movement'
              % (LAYER_NAMES[layer], subset[FIRING_RATE].mean(),
                 subset['fr_during_movement'].mean()))

    for state, metric in [('stationary', FIRING_RATE),
                          ('movement', 'fr_during_movement')]:
        layer_p, _, method = lmer_pvalues(unit_df, metric)
        difference = (unit_df.loc[unit_df['layer'] == 'L5'][metric].mean()
                      - unit_df.loc[unit_df['layer'] == 'L2'][metric].mean())
        print('  %s: L5 - L2/3 = %.2f spks/s, layer p = %.2g (%s)'
              % (state, difference, layer_p, method))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for layer in LAYER_ORDER:
            subset = unit_df.loc[unit_df['layer'] == layer]
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            ax.scatter(subset[FIRING_RATE], subset['fr_during_movement'],
                       color=color, lw=0, s=SMALL_DOT * 2, alpha=0.6)
            ax.scatter(subset[FIRING_RATE].mean(),
                       subset['fr_during_movement'].mean(),
                       color=color, lw=0, s=BIG_DOT * 3, zorder=10)

        unity = np.array([0.01, 100])
        ax.plot(unity, unity, linestyle='--', color='gray', lw=1, zorder=0)

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(FIRING_RATE_LABEL, size=11)
        ax.set_ylabel('Firing rate during \nmovement period (spks/s)', size=11)

    if save:
        config.save_fig(fig, name='figure_s8a_stationary_vs_movement_fr',
                        subfolder='figure_s8')

    return fig


def plot_panel_b(unit_df, folder=None, save=True):
    """Panel B: how many cells each recording contributed."""
    folder = folder or FIRING_RATE_FOLDER
    twop_counts = pd.read_csv(os.path.join(folder, TWOP_COUNT_TABLE))

    # Four categories along the x axis, each a list of per-recording counts
    categories = []
    for layer in LAYER_ORDER:
        counts = unit_df.loc[unit_df['layer'] == layer].groupby('exp').size()
        categories.append(('Ephys \n%s' % ('L2/3' if layer == 'L2' else 'L5'),
                           LAYER_TO_GENOTYPE[layer], counts.values))
    for genotype, name in [('camkii', 'L2/3'), ('rbp4', 'L5')]:
        counts = twop_counts.loc[twop_counts['genotype'] == genotype]['n_cells']
        categories.append(('2P \n%s' % name, genotype, counts.values))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(2.5, 3)

        rng = np.random.default_rng(0)
        for position, (label, genotype, counts) in enumerate(categories):
            color = config.GENOTYPE_COLORS[genotype]
            # The middle is the median, since the counts are heavily skewed
            median = np.median(counts)
            sem = np.std(counts) / np.sqrt(len(counts))

            ax.scatter(rng.normal(position, 0.02, len(counts)), counts,
                       color=color, alpha=0.1, lw=0, s=10)
            ax.scatter(position, median, color=color)
            ax.plot([position, position], [median - sem, median + sem],
                    color=color)

            print('Figure S8B %s: median %d cells over %d recordings'
                  % (label.replace('\n', ''), median, len(counts)))

        ax.set_yscale('log')
        ax.set_xticks(np.arange(len(categories)))
        ax.set_xticklabels([label for label, _, _ in categories], size=11)
        ax.set_xlim([-0.5, len(categories) - 0.5])
        ax.set_ylabel('Cell count', size=11)

    if save:
        config.save_fig(fig, name='figure_s8b_cell_counts',
                        subfolder='figure_s8')

    return fig


def plot_rate_panel(unit_df, panel, metric, y_label, save=True):
    """One of panels C, D, G, H and I: a metric against firing rate."""
    per_exp, layer_means = binned_by_rate(unit_df, metric)

    layer_p, rate_p, method = lmer_pvalues(unit_df, metric, FIRING_RATE)
    print('Figure S8%s (%s): layer p = %.2g, firing rate p = %.2g (%s)'
          % (panel, metric, layer_p, rate_p, method))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for layer in LAYER_ORDER:
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            layer_df = per_exp.loc[per_exp['layer'] == layer]

            for _, exp_df in layer_df.groupby('exp'):
                ax.plot(exp_df['fr_bin_midpoint'], exp_df[metric],
                        color=color, lw=THIN_LW, alpha=FAINT)
                ax.scatter(exp_df['fr_bin_midpoint'], exp_df[metric],
                           color=color, lw=0, s=SMALL_DOT, alpha=FAINT)

        for layer in LAYER_ORDER:
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            midpoints, means = layer_means[layer]
            ax.plot(midpoints, means, color=color, lw=THICK_LW)
            ax.scatter(midpoints, means, color=color, lw=0, s=BIG_DOT)

        ax.set_xscale('log')
        ax.set_xticks(RATE_TICKS)
        ax.set_xlabel(FIRING_RATE_LABEL, size=11)
        ax.set_ylabel(y_label, size=11)

    if save:
        config.save_fig(fig, name='figure_s8%s_%s_vs_firing_rate'
                                  % (panel.lower(), metric),
                        subfolder='figure_s8')

    return fig


def plot_time_bin_panel(time_bin_df, panel, metric, y_label, save=True):
    """One of panels E and F: a metric against the bin width it was computed at."""
    per_exp = time_bin_df.groupby(['exp', 'layer', 'time_bin'])[metric] \
                         .mean().reset_index()

    layer_p, bin_p, method = lmer_pvalues(
        per_exp.assign(exp=per_exp['exp']), metric, 'time_bin')
    print('Figure S8%s (%s): layer p = %.2g, time bin p = %.2g (%s)'
          % (panel, metric, layer_p, bin_p, method))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for layer in LAYER_ORDER:
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            layer_df = per_exp.loc[per_exp['layer'] == layer]

            for _, exp_df in layer_df.groupby('exp'):
                ax.plot(exp_df['time_bin'], exp_df[metric], color=color,
                        lw=THIN_LW, alpha=FAINT)
                ax.scatter(exp_df['time_bin'], exp_df[metric], color=color,
                           lw=0, s=SMALL_DOT, alpha=FAINT)

        for layer in LAYER_ORDER:
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            means = per_exp.loc[per_exp['layer'] == layer] \
                           .groupby('time_bin')[metric].mean()
            ax.plot(means.index, means.values, color=color, lw=THICK_LW,
                    zorder=3)
            ax.scatter(means.index, means.values, color=color, lw=0,
                       s=BIG_DOT, zorder=3)

        ax.set_xscale('log')
        ax.set_xlabel('Time bin (s)', size=11)
        ax.set_ylabel(y_label, size=11)

    if save:
        config.save_fig(fig, name='figure_s8%s_%s_vs_time_bin'
                                  % (panel.lower(), metric),
                        subfolder='figure_s8')

    return fig


def plot_panel_j(stim_df, save=True):
    """Panel J: stimulus-related variance against the bin width."""
    per_exp = stim_df.groupby(['exp_id', 'layer', 'time_bin'])[
        STIM_VARIANCE_METRIC].mean().reset_index()

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for layer in LAYER_ORDER:
            color = config.GENOTYPE_COLORS[LAYER_TO_GENOTYPE[layer]]
            layer_df = per_exp.loc[per_exp['layer'] == layer]

            for _, exp_df in layer_df.groupby('exp_id'):
                ax.plot(exp_df['time_bin'], exp_df[STIM_VARIANCE_METRIC],
                        color=color, lw=THIN_LW, alpha=FAINT)
                ax.scatter(exp_df['time_bin'], exp_df[STIM_VARIANCE_METRIC],
                           color=color, lw=0, s=10, alpha=FAINT)

            means = layer_df.groupby('time_bin')[STIM_VARIANCE_METRIC].mean()
            ax.plot(means.index, means.values, color=color, lw=THICK_LW)
            ax.scatter(means.index, means.values, color=color, lw=0, s=BIG_DOT)

            largest = means.index.max()
            print('Figure S8J %s: %.2f at the %g s bin'
                  % (LAYER_NAMES[layer], means.loc[largest], largest))

        # Symmetric log, so that the bins where the estimate falls below noise
        # stay visible without compressing everything above zero
        ax.set_yscale('symlog')
        ax.set_xlabel('Time bin (s)', size=11)
        ax.set_ylabel('Stimulus-related variance', size=11)

    if save:
        config.save_fig(fig, name='figure_s8j_stim_variance_vs_time_bin',
                        subfolder='figure_s8')

    return fig


def main():
    unit_df = load_unit_metrics()
    plot_panel_a(unit_df)
    plot_panel_b(unit_df)
    for panel, metric, y_label in RATE_PANELS:
        plot_rate_panel(unit_df, panel, metric, y_label)

    time_bin_df = load_time_bin_metrics()
    for panel, metric, y_label in TIME_BIN_PANELS:
        plot_time_bin_panel(time_bin_df, panel, metric, y_label)

    plot_panel_j(load_stim_variance())


if __name__ == '__main__':
    main()
