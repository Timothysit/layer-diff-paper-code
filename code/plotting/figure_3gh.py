"""
Figure 3G, 3H: SVCA summary metrics per session, by layer and behavioural state.

(G) The fraction of reliable variance carried by the first shared variance
    component in each session, for L2/3 and L5 during stationary and during
    movement periods.  One dot per session; the faint lines join the same
    session across the two states.
(H) The same for the power-law exponent of the variance decay, fitted from the
    second component onwards.

Each state is tested for a layer difference with a linear mixed effects model
with a random intercept per mouse, and the two states are compared with an
interaction term in a single model over both.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    One file per session: the reliable variance of each shared variance
    component during movement (``movement_sneur``) and stationary
    (``non_movement_sneur``) periods, plus the session identifiers.

Usage
-----
    uv run --group lme python -m plotting.figure_3gh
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
from .figure_3cf import get_powerlaw


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

# Behavioural state -> the array holding that state's spectrum.  The condition
# names are the ones the mixed effects models are fitted on.
STATES = [
    ('non-movement', 'non_movement_sneur', 'Stationary'),
    ('movement', 'movement_sneur', 'Movement'),
]

# Category positions: the two layers of each state sit close together, with a
# gap between the states
BOX_POS = {
    ('camkii', 'non-movement'): 0.0,
    ('rbp4', 'non-movement'): 0.5,
    ('camkii', 'movement'): 1.5,
    ('rbp4', 'movement'): 2.0,
}

METRIC_INFO = {
    'sneur': dict(
        panel='G',
        label='SVC1 fraction covariance',
        bracket_pos={'non-movement': 1.0, 'movement': 1.0},
        interaction_pos=1.12,
    ),
    'alpha': dict(
        panel='H',
        label=r'SVC $\alpha$',
        bracket_pos={'non-movement': 1.8, 'movement': 1.6},
        interaction_pos=1.95,
    ),
}


def load_svca_metrics():
    """
    One row per session and behavioural state.

    ``sneur`` is the share of reliable variance in the first shared variance
    component; ``alpha`` is the power-law exponent of the rest of the spectrum.
    """
    paths = sorted(glob.glob(os.path.join(SVCA_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No SVCA files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (SVCA_FOLDER, config.DATA_ROOT))

    rows = []
    for path in paths:
        with np.load(path) as data:
            for condition, key, _ in STATES:
                spectrum = data[key] / np.sum(data[key])
                tail = spectrum[1:]
                alpha, _ = get_powerlaw(tail, np.arange(0, len(tail)))
                rows.append(dict(
                    subject=str(data['mouse_name']),
                    genotype=str(data['genotype']),
                    condition=condition,
                    sneur=spectrum[0],
                    alpha=alpha,
                ))

    df = pd.DataFrame(rows)
    df['genotype-condition'] = df['genotype'] + '-' + df['condition']
    return df


def lmer_pvalue(df, metric, formula_rhs, term_index):
    """
    p-value of one term of a mixed effects model with a random intercept per
    mouse, as reported in the figure legend.

    Uses lme4 through pymer4, which is what the paper used.  Falls back to
    statsmodels when that is unavailable, and says so, since the two fits do not
    give identical p-values.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so the layer comparisons fall back to '
            'statsmodels MixedLM. The paper reports the lme4 fit; install it '
            'with `uv sync --group lme` (needs R with lme4, and R development '
            'headers for rpy2 to build).')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('%s ~ %s' % (metric, formula_rhs), df,
                            groups=df['subject']).fit()
        return model.pvalues.iloc[term_index], 'statsmodels MixedLM'

    model_fit = Lmer('%s ~ %s + (1 | subject)' % (metric, formula_rhs),
                     data=df).fit()
    if term_index == -1:
        # The interaction term, whose p-value lme4 reports directly
        return model_fit['P-val'].iloc[-1], 'lme4 via pymer4'
    # Two-sided t-test on the term, with lme4's Satterthwaite dof
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[term_index]),
                        model_fit['DF'].iloc[term_index]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel(df, metric, save=True):
    """One of the two boxplot panels, with its layer and interaction tests."""
    info = METRIC_INFO[metric]

    # Layer difference within each state, and whether it differs between states
    state_p_vals = {}
    for condition, _, _ in STATES:
        subset = df.loc[df['condition'] == condition]
        state_p_vals[condition], method = lmer_pvalue(
            subset, metric, 'genotype', 1)

    interaction_p_val, _ = lmer_pvalue(
        df, metric, 'condition + genotype + condition : genotype', -1)

    print('Figure 3%s (%s), %s' % (info['panel'], metric, method))
    for condition, _, title in STATES:
        print('  %s: layer difference p = %.4f' % (title, state_p_vals[condition]))
        for genotype in config.GENOTYPE_ORDER:
            values = df.loc[(df['genotype'] == genotype)
                            & (df['condition'] == condition)][metric].values
            print('    %s: %.3f +/- %.3f over %d sessions'
                  % (config.GENOTYPE_TO_LAYER[genotype], np.mean(values),
                     np.std(values) / np.sqrt(len(values)), len(values)))
    print('  interaction p = %.5f' % interaction_p_val)

    # Boxes are ordered L2/3 then L5 within each state, stationary state first
    groups = [(genotype, condition) for condition, _, _ in STATES
              for genotype in ['camkii', 'rbp4']]

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=df,
            group_cond_name='genotype-condition',
            variable_name=metric,
            box_colors=[config.GENOTYPE_COLORS[genotype]
                        for genotype, _ in groups],
            group_name_order=['%s-%s' % group for group in groups],
            custom_cond_pos=[BOX_POS[group] for group in groups],
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        for genotype in config.GENOTYPE_ORDER:
            per_state = [
                df.loc[(df['genotype'] == genotype)
                       & (df['condition'] == condition)][metric].values
                for condition, _, _ in STATES]
            positions = [BOX_POS[(genotype, condition)]
                         for condition, _, _ in STATES]
            color = config.GENOTYPE_COLORS[genotype]

            plot_utils.scatter_individual_points(
                ax, values_per_group=per_state, colors=[color, color],
                group_pos=positions, orientation='vertical')

            # Join each session's two states, so the within-session change is
            # visible on top of the group summaries
            for stationary, movement in zip(*per_state):
                ax.plot(positions, [stationary, movement], color=color,
                        lw=0.5, alpha=0.3)

        for condition, _, _ in STATES:
            plot_utils.add_significance_bracket(
                ax, state_p_vals[condition],
                bracket_pos=info['bracket_pos'][condition],
                group_pos=(BOX_POS[('camkii', condition)],
                           BOX_POS[('rbp4', condition)]),
                tick_length=0.02, text_offset=0.01, orientation='vertical')

        # The interaction spans the two states, drawn above both brackets
        plot_utils.add_significance_bracket(
            ax, interaction_p_val, bracket_pos=info['interaction_pos'],
            group_pos=(0.25, 1.75), tick_length=0.03, text_offset=0.01,
            orientation='vertical')
        # Offset in points, so the label clears the stars whatever the y range
        ax.annotate('Interaction', xy=(1.0, info['interaction_pos']),
                    xytext=(0, 16), textcoords='offset points',
                    ha='center', va='bottom', size=10, annotation_clip=False)

        ax.set_xticks(list(BOX_POS.values()))
        ax.set_xticklabels(['L2/3', 'L5', 'L2/3', 'L5'])
        ax.set_ylabel(info['label'], size=11)

        # State labels sit under each pair, as in the assembled figure
        for condition, _, title in STATES:
            centre = (BOX_POS[('camkii', condition)]
                      + BOX_POS[('rbp4', condition)]) / 2
            ax.annotate(title, xy=(centre, 0), xytext=(0, -38),
                        xycoords=('data', 'axes fraction'),
                        textcoords='offset points', ha='center', size=10,
                        annotation_clip=False)

    if save:
        config.save_fig(fig, name='figure_3%s_svca_%s_boxplot'
                                  % (info['panel'].lower(), metric),
                        subfolder='figure_3')

    return fig


def main():
    df = load_svca_metrics()
    for metric in METRIC_INFO:
        plot_panel(df, metric)


if __name__ == '__main__':
    main()
