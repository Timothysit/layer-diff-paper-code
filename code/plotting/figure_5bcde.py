"""
Figure 5B-E: cvPCA of visual responses in L2/3 and L5.

(B) Fraction of reliable variance carried by each dimension of the visual
    subspace, averaged over sessions, on a linear axis.
(C) The share taken by the first dimension, per session.
(D) The same spectrum on log-log axes, with a power law fitted from the second
    dimension onwards.
(E) The exponent of that fit, per session.

L2/3 carries much more of its visual variance in the first dimension than L5,
while the decay of the remaining dimensions is similar between layers.

Inputs
------
single-roi-pixel-cvPCA-use-coord/*.npz
    One file per session: ``vid_train_test_cov_per_subsample``, the cross
    validated covariance of each visual dimension, over subsamples of cells and
    over held-out repeat pairs.

Usage
-----
    uv run --group lme python -m plotting.figure_5bcde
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


CVPCA_FOLDER = config.data_path('single-roi-pixel-cvPCA-use-coord')

SPECTRUM_KEY = 'vid_train_test_cov_per_subsample'

# The last dimensions are dominated by cross-validation noise, so the power law
# is fitted without them
N_END_PCS_TO_SKIP = 10

# Order the layers are drawn in, matching the original: L2/3 points sit over L5,
# and each element type is drawn for both layers before the next begins
DRAW_ORDER = ['rbp4', 'camkii']

METRIC_INFO = {
    'vis_PC1_size': dict(
        panel='C',
        label='Visual dimension 1\nfraction variance',
        bracket_pos=0.9,
    ),
    'vis_alpha': dict(
        panel='E',
        label=r'cvPC 2 - $n$ slope',
        bracket_pos=2.6,
    ),
}


def load_cvpca():
    """
    Read every session's visual cvPCA spectrum.

    Returns the per-session spectra grouped by layer for panels B and D, the
    number of mice per layer, and a dataframe with a row per session for panels
    C and E.
    """
    paths = sorted(glob.glob(os.path.join(CVPCA_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No cvPCA files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (CVPCA_FOLDER, config.DATA_ROOT))

    spectra = {genotype: [] for genotype in DRAW_ORDER}
    mice = {genotype: set() for genotype in DRAW_ORDER}
    rows = []

    for path in paths:
        mouse_name = os.path.basename(path).split('_')[0]
        genotype = config.SUBJECT_TO_GENOTYPE[mouse_name]
        with np.load(path) as data:
            # Averaged over subsamples of cells and over repeat pairs
            mean_vals = np.mean(data[SPECTRUM_KEY], axis=(0, 1))

        # Panels B and D zero the dimensions whose cross-validated covariance
        # came out negative, then normalise; panels C and E normalise the raw
        # values, as in the original.
        zeroed = np.where(mean_vals < 0, 0, mean_vals)
        spectra[genotype].append(zeroed / np.sum(zeroed))
        mice[genotype].add(mouse_name)

        scaled = mean_vals / np.sum(mean_vals)
        tail = scaled[:-N_END_PCS_TO_SKIP]
        alpha, _ = get_powerlaw(tail, np.arange(1, len(tail)))
        rows.append(dict(mouse_name=mouse_name, mouseType=genotype,
                         vis_PC1_size=scaled[0], vis_alpha=alpha))

    spectra = {g: np.array(v) for g, v in spectra.items()}
    for genotype in DRAW_ORDER:
        print('%s: %d sessions, %d mice, %d visual dimensions'
              % (config.GENOTYPE_TO_LAYER[genotype], len(spectra[genotype]),
                 len(mice[genotype]), spectra[genotype].shape[1]))

    return spectra, {g: len(m) for g, m in mice.items()}, pd.DataFrame(rows)


def mean_and_sem(session_spectra, n_mice):
    """Mean spectrum over sessions, with the standard error across mice."""
    return (np.mean(session_spectra, axis=0),
            np.std(session_spectra, axis=0) / np.sqrt(n_mice))


def plot_spectrum(spectra, n_mice, y_scale='linear', save=True):
    """Panel B (linear) or panel D (log-log, with the power-law fits)."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        stats = {genotype: mean_and_sem(spectra[genotype], n_mice[genotype])
                 for genotype in DRAW_ORDER}
        dims = np.arange(1, len(stats[DRAW_ORDER[0]][0]) + 1)

        for genotype in DRAW_ORDER:
            mean = stats[genotype][0]
            color = config.GENOTYPE_COLORS[genotype]
            if y_scale == 'log':
                ax.scatter(dims, mean, color=color, s=12, lw=0)
            else:
                ax.plot(dims, mean, color=color)

        # The error band skips the first dimension on the log axes, where it
        # would otherwise dominate the panel
        band_from = 1 if y_scale == 'log' else 0
        for genotype in DRAW_ORDER:
            mean, sem = stats[genotype]
            ax.fill_between(dims[band_from:], (mean - sem)[band_from:],
                            (mean + sem)[band_from:],
                            color=config.GENOTYPE_COLORS[genotype],
                            lw=0, alpha=0.4)

        if y_scale == 'log':
            ax.set_yscale('log')
            ax.set_xscale('log')
            for genotype in ['camkii', 'rbp4']:
                mean = stats[genotype][0]
                tail = mean[:-N_END_PCS_TO_SKIP]
                alpha, y_pred = get_powerlaw(tail, np.arange(1, len(tail)))
                # y_pred[i] is the fit at rank i+1, so the line starts at rank 2
                ranks = np.arange(1, len(tail) + 1)
                ax.plot(ranks[1:], y_pred[1:],
                        color=config.GENOTYPE_COLORS[genotype])
                print('Figure 5D %s: alpha = %.4f'
                      % (config.GENOTYPE_TO_LAYER[genotype], alpha))
            ax.set_ylim([1e-4, 1])
        else:
            for genotype in DRAW_ORDER:
                print('Figure 5B %s: first dimension carries %.1f%% of variance'
                      % (config.GENOTYPE_TO_LAYER[genotype],
                         stats[genotype][0][0] * 100))
            ax.set_ylim([-0.05, 0.8])
            ax.set_xticks([1, 25, 50, 75])

        ax.set_ylabel('Fraction variance within \n visual subspace', size=11)
        ax.set_xlabel('Visual dimension', size=11)

    if save:
        panel = 'd' if y_scale == 'log' else 'b'
        config.save_fig(fig, name='figure_5%s_cvpca_spectrum_%s_scale'
                                  % (panel, y_scale),
                        subfolder='figure_5')

    return fig


def lmer_layer_pvalue(df, metric):
    """
    p-value for the layer difference from a mixed effects model with a random
    intercept per mouse, as reported in the figure legend.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so the layer comparison falls back to '
            'statsmodels MixedLM. The paper reports the lme4 fit; install it '
            'with `uv sync --group lme`.')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('%s ~ mouseType' % metric, df,
                            groups=df['mouse_name']).fit()
        return model.pvalues.iloc[1], 'statsmodels MixedLM'

    model_fit = Lmer('%s ~ mouseType + (1 | mouse_name)' % metric,
                     data=df).fit()
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[1]),
                        model_fit['DF'].iloc[1]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel_ce(df, metric, save=True):
    """Panel C or E: the per-session metric, by layer."""
    info = METRIC_INFO[metric]
    p_val, method = lmer_layer_pvalue(df, metric)

    print('Figure 5%s (%s), %s: p = %.4f' % (info['panel'], metric, method, p_val))
    for genotype in ['camkii', 'rbp4']:
        values = df.loc[df['mouseType'] == genotype][metric].values
        print('  %s: %.3f +/- %.3f over %d sessions'
              % (config.GENOTYPE_TO_LAYER[genotype], np.mean(values),
                 np.std(values) / np.sqrt(len(values)), len(values)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        # L2/3 sits at position 0 here, so this panel is not flipped the way the
        # boxplots of Figures 1 to 3 are
        group_order = ['camkii', 'rbp4']
        fig, ax = plot_utils.plot_boxplot(
            df=df,
            group_cond_name='mouseType',
            variable_name=metric,
            box_colors=[config.GENOTYPE_COLORS[g] for g in group_order],
            group_name_order=group_order,
            vert_boxplot=True,
            show_outlier=True,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[df.loc[df['mouseType'] == g][metric].values
                              for g in group_order],
            colors=[config.GENOTYPE_COLORS[g] for g in group_order],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=info['bracket_pos'], group_pos=(0, 1),
            tick_length=0.02, text_offset=0.01, orientation='vertical',
        )

        ax.set_xticklabels(['Layer 2/3', 'Layer 5'], size=11)
        ax.set_ylabel(info['label'], size=11)

    if save:
        config.save_fig(fig, name='figure_5%s_%s_boxplot'
                                  % (info['panel'].lower(), metric),
                        subfolder='figure_5')

    return fig


def main():
    spectra, n_mice, df = load_cvpca()
    plot_spectrum(spectra, n_mice, y_scale='linear')
    plot_spectrum(spectra, n_mice, y_scale='log')
    for metric in METRIC_INFO:
        plot_panel_ce(df, metric)


if __name__ == '__main__':
    main()
