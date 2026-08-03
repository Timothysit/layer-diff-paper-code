"""
Figure 5G-I: overlap between the spontaneous and visual subspaces.

Visual activity is projected onto the subspace defined by spontaneous activity,
and cvPCA is applied to that projection, so each dimension carries a share of
the variance that the two subspaces have in common.

(G) That share per dimension over stationary periods, averaged over sessions.
(H) The same over movement periods.
(I) The share taken by the first dimension, per session, during movement.

The overlap is almost entirely one-dimensional in L2/3 and less so in L5.

Inputs
------
SVC_stim_response_overlap/sum-to-one/*.csv
    One csv per session, one row per dimension per behavioural state:
    ``frac_covariance_all`` is that dimension's share of the shared variance,
    normalised to sum to one over the dimensions.

Usage
-----
    python -m plotting.figure_5ghi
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


OVERLAP_FOLDER = config.data_path('SVC_stim_response_overlap', 'sum-to-one')

METRIC = 'frac_covariance_all'

# Behavioural state as it appears in the csv, and the panel it is drawn in
STATES = [
    ('non_movement', 'Stationary', 'G'),
    ('movement', 'Movement', 'H'),
]

# Panel I summarises the first dimension of the movement state
SUMMARY_STATE = 'movement'
SUMMARY_PC = 0

# The published test groups sessions by mouse and date only, so the two or three
# recordings made on one day collapse into a single value and the test runs on
# 5 and 9 numbers rather than the 18 and 16 sessions that are plotted and that
# the legend reports.  Set this to ('subject', 'exp_date', 'exp_num') to test the
# sessions themselves; the printout gives both either way.
TEST_GROUPING = ('subject', 'exp_date')

Y_LABEL = 'Fraction variance within\noverlap subspace'

# Order the layers are drawn in, matching the original: both curves, then both
# error bands over them, with L2/3 last
DRAW_ORDER = ['rbp4', 'camkii']


def load_overlap():
    """Every session's overlap spectrum, one row per dimension and state."""
    paths = sorted(glob.glob(os.path.join(OVERLAP_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (OVERLAP_FOLDER, config.DATA_ROOT))

    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    for state, title, _ in STATES:
        subset = df.loc[df['movement_state'] == state]
        print('%s: %d sessions, %d dimensions'
              % (title,
                 subset.groupby(['subject', 'exp_date', 'exp_num']).ngroups,
                 subset['pc'].nunique()))
    return df


def mean_and_sem(df, genotype, state):
    """
    Mean overlap spectrum over sessions, with the standard error across mice.

    As elsewhere in the paper the spread is taken over sessions but divided by
    the root of the number of mice.
    """
    subset = df.loc[(df['genotype'] == genotype)
                    & (df['movement_state'] == state)]
    n_mice = subset['subject'].nunique()
    grouped = subset.groupby('pc')[METRIC]
    return (grouped.mean().index.values + 1,
            grouped.mean().values,
            grouped.std().values / np.sqrt(n_mice))


def plot_panels_gh(df, save=True):
    """Panels G and H: the overlap spectrum in each behavioural state."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, 2)
        fig.set_size_inches(6, 3)

        for ax, (state, title, panel) in zip(axs, STATES):
            stats = {genotype: mean_and_sem(df, genotype, state)
                     for genotype in DRAW_ORDER}

            for genotype in DRAW_ORDER:
                dims, mean, _ = stats[genotype]
                ax.plot(dims, mean, color=config.GENOTYPE_COLORS[genotype])
            for genotype in DRAW_ORDER:
                dims, mean, sem = stats[genotype]
                ax.fill_between(dims, mean - sem, mean + sem,
                                color=config.GENOTYPE_COLORS[genotype],
                                lw=0, alpha=0.4)

                print('Figure 5%s %s: first dimension carries %.1f%% +/- %.1f%%'
                      % (panel, config.GENOTYPE_TO_LAYER[genotype],
                         mean[0] * 100, sem[0] * 100))

            ax.set_title(title, size=11)
            ax.set_xlabel('Spontaneous dimension', size=11)

        axs[0].set_ylabel(Y_LABEL, size=11)

    if save:
        config.save_fig(fig, name='figure_5gh_overlap_spectrum',
                        subfolder='figure_5')

    return fig


def plot_panel_i(df, save=True):
    """Panel I: the first dimension's share per session, during movement."""
    subset = df.loc[(df['movement_state'] == SUMMARY_STATE)
                    & (df['pc'] == SUMMARY_PC)]

    def grouped_values(keys):
        grouped = subset.groupby(['genotype'] + list(keys))[METRIC].mean()
        grouped = grouped.reset_index()
        return {genotype: grouped.loc[grouped['genotype'] == genotype][METRIC].values
                for genotype in ['camkii', 'rbp4']}

    # The dots and boxes show every session, as in the original
    values = {genotype: subset.loc[subset['genotype'] == genotype][METRIC].values
              for genotype in ['camkii', 'rbp4']}

    tested = grouped_values(TEST_GROUPING)
    _, p_val = sstats.ranksums(tested['camkii'], tested['rbp4'])

    print('Figure 5I: rank sum p = %.4f, grouping by %s'
          % (p_val, ' + '.join(TEST_GROUPING)))
    for genotype in ['camkii', 'rbp4']:
        vals = values[genotype]
        print('  %s: %.1f%% +/- %.1f%% over %d sessions (%d tested values)'
              % (config.GENOTYPE_TO_LAYER[genotype], np.mean(vals) * 100,
                 np.std(vals) / np.sqrt(len(vals)) * 100, len(vals),
                 len(tested[genotype])))

    per_session = grouped_values(('subject', 'exp_date', 'exp_num'))
    _, p_session = sstats.ranksums(per_session['camkii'], per_session['rbp4'])
    print('  testing the sessions themselves instead would give p = %.4f'
          % p_session)

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        group_order = ['camkii', 'rbp4']
        fig, ax = plot_utils.plot_boxplot(
            df=subset,
            group_cond_name='genotype',
            variable_name=METRIC,
            box_colors=[config.GENOTYPE_COLORS[g] for g in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[values[g] for g in group_order],
            colors=[config.GENOTYPE_COLORS[g] for g in group_order],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=1.0, group_pos=(0, 1),
            tick_length=0.02, text_offset=0.01, orientation='vertical',
        )

        ax.set_xticklabels(['Layer 2/3', 'Layer 5'], size=11)
        ax.set_ylabel(Y_LABEL, size=11)
        ax.spines['bottom'].set_bounds([0, 1])

    if save:
        config.save_fig(fig, name='figure_5i_overlap_pc1_boxplot',
                        subfolder='figure_5')

    return fig


def main():
    df = load_overlap()
    plot_panels_gh(df)
    plot_panel_i(df)


if __name__ == '__main__':
    main()
