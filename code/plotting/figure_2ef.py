"""
Figure 2E, 2F: population coupling in stationary versus movement periods,
summarised over all sessions.

(E) Cumulative histogram, over every recorded cell, of the ratio between its
    population coupling during stationary periods and during movement periods.
    The L2/3 curve lies to the right of 1 and the L5 curve to the left.
(F) The same ratio summarised per session -- the median over the cells of that
    session -- as a boxplot with one dot per session.  Each layer is tested
    against a ratio of 1, and the two layers are compared with a linear mixed
    effects model with a random intercept per mouse.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    One file per session: each cell's population coupling computed over movement
    bins (``movement_pop_coupling``) and over stationary bins
    (``non_movement_pop_coupling``), plus the session identifiers.

Usage
-----
    python -m plotting.figure_2ef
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


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

METRIC = 'nmov_over_mov_pop_coupling'

RATIO_BINS = np.linspace(0, 2, 50)  # histogram bins of panel E
BRACKET_POS = 1.6                   # height of the between-layer bracket in F
# Where the two 'ratio differs from 1' brackets sit on the category axis
DIFF_FROM_ONE_POS = {'camkii': 0.7, 'rbp4': -0.3}


def load_pop_coupling():
    """
    Read every session's population coupling.

    Returns one dataframe with a row per cell (panel E) and one with a row per
    session holding the median ratio over that session's cells (panel F).
    """
    paths = sorted(glob.glob(os.path.join(SVCA_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No SVCA files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (SVCA_FOLDER, config.DATA_ROOT))

    cell_rows, session_rows = [], []
    for path in paths:
        with np.load(path) as data:
            session = dict(
                subject=str(data['mouse_name']),
                exp_date=str(data['exp_date']),
                exp_num=str(data['exp_num']),
                genotype=str(data['genotype']),
            )
            ratio = (data['non_movement_pop_coupling']
                     / data['movement_pop_coupling'])

        cell_rows.append(pd.DataFrame(dict(session, **{METRIC: ratio})))
        # The session summary divides cell by cell and then takes the median,
        # rather than taking the ratio of the two session means.
        session_rows.append(dict(session, **{METRIC: np.median(ratio)}))

    return (pd.concat(cell_rows, ignore_index=True),
            pd.DataFrame(session_rows))


def lmer_layer_pvalue(session_df):
    """
    p-value for the layer difference from a mixed effects model with a random
    intercept per mouse, as reported in the figure legend.

    Uses lme4 through pymer4, which is what the paper used.  That needs R with
    lme4 and a working rpy2; if it is unavailable this falls back to statsmodels
    and says so, since the two fits do not give identical p-values.
    """
    formula = '%s ~ genotype + (1 | subject)' % METRIC
    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so the layer comparison falls back to '
            'statsmodels MixedLM. The paper reports the lme4 fit; install it '
            'with `uv sync --group lme` (needs R with lme4, and R development '
            'headers for rpy2 to build).')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('%s ~ genotype' % METRIC, session_df,
                            groups=session_df['subject']).fit()
        return model.pvalues['genotype[T.rbp4]'], 'statsmodels MixedLM'

    model_fit = Lmer(formula, data=session_df).fit()
    # Two-sided t-test on the genotype term, with lme4's Satterthwaite dof
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[1]),
                        model_fit['DF'].iloc[1]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel_e(cell_df, save=True):
    """Cumulative histogram of the per-cell ratio, one curve per layer."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        for genotype in config.GENOTYPE_ORDER:
            ratio = cell_df.loc[cell_df['genotype'] == genotype][METRIC].values
            # Cells whose ratio falls outside the bin range are left out
            counts, _ = np.histogram(ratio, bins=RATIO_BINS, density=True)
            ax.plot(RATIO_BINS[1:], np.cumsum(counts) / np.sum(counts),
                    color=config.GENOTYPE_COLORS[genotype])

            print('Figure 2E %s: %d cells, median ratio %.4f'
                  % (config.GENOTYPE_TO_LAYER[genotype], len(ratio),
                     np.nanmedian(ratio)))

        ax.axvline(1, linestyle='--', color='gray', zorder=-1)
        ax.set_xlabel('Stationary / movement \n population coupling', size=11)
        ax.set_ylabel('Cumulative proportion of cells', size=11)

    if save:
        config.save_fig(fig, name='figure_2e_pop_coupling_ratio_cumulative',
                        subfolder='figure_2')

    return fig


def plot_panel_f(session_df, save=True):
    """Boxplot of the per-session ratio, with the layer comparison and tests."""
    layer_vals = {
        genotype: session_df.loc[session_df['genotype'] == genotype][METRIC].values
        for genotype in config.GENOTYPE_ORDER
    }

    p_val, method = lmer_layer_pvalue(session_df)
    print('Figure 2F: layer difference p = %.4f (%s)' % (p_val, method))
    for genotype, values in layer_vals.items():
        n_mice = session_df.loc[session_df['genotype'] == genotype]['subject'].nunique()
        _, p_vs_one = sstats.ttest_1samp(values, 1)
        print('  %s: %d sessions, %d mice, median ratio %.4f, '
              'differs from 1 with p = %.6f'
              % (config.GENOTYPE_TO_LAYER[genotype], len(values), n_mice,
                 np.median(values), p_vs_one))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='genotype',
            variable_name=METRIC,
            box_colors=[config.GENOTYPE_COLORS[g] for g in config.GENOTYPE_ORDER],
            group_name_order=config.GENOTYPE_ORDER,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[layer_vals[g] for g in config.GENOTYPE_ORDER],
            colors=[config.GENOTYPE_COLORS[g] for g in config.GENOTYPE_ORDER],
            group_pos=(0, 1),
            orientation='vertical',
        )

        # A ratio of 1 is no change in coupling between the two states
        ax.plot([-0.5, 1.5], [1, 1], linestyle='--', color='gray', zorder=-2,
                lw=1.5)

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=BRACKET_POS, group_pos=(0, 1),
            tick_length=0.02, text_offset=0.01, orientation='vertical',
        )

        # Each layer separately against a ratio of 1, bracketed beside its box
        for genotype, group_pos in [('rbp4', 0), ('camkii', 1)]:
            values = layer_vals[genotype]
            _, p_vs_one = sstats.ttest_1samp(values, 1)
            median = np.median(values)
            x_loc = DIFF_FROM_ONE_POS[genotype]
            tick_length = -0.05

            ax.plot([x_loc, x_loc], [1, median], color='black', lw=1)
            ax.plot([x_loc - tick_length, x_loc], [1, 1], color='black', lw=1)
            ax.plot([x_loc - tick_length, x_loc], [median, median],
                    color='black', lw=1)
            ax.text(x_loc, median, plot_utils.p_val_to_stars(p_vs_one),
                    ha='left', va='center', rotation=90)

        # Flip so the panel reads Layer 2/3 then Layer 5, left to right
        ax.set_xlim([1.5, -0.5])
        ax.set_xticklabels(['Layer 5', 'Layer 2/3'])
        ax.set_ylabel('Stationary / movement \n population coupling', size=11)
        ax.spines['right'].set_bounds([0, 1])
        ax.set_title('p = %.4f' % p_val, size=11)

    if save:
        config.save_fig(fig, name='figure_2f_pop_coupling_ratio_boxplot',
                        subfolder='figure_2')

    return fig


def main():
    cell_df, session_df = load_pop_coupling()
    plot_panel_e(cell_df)
    plot_panel_f(session_df)


if __name__ == '__main__':
    main()
