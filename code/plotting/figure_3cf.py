"""
Figure 3C-F: SVCA variance spectra in L2/3 and L5.

(C) Fraction of reliable variance carried by each shared variance component,
    averaged over sessions, during stationary periods.  Shading is the standard
    error across mice.
(D) The same on log-log axes, with a power law fitted from the second component
    onwards; the exponent alpha is the decay rate of the spectrum.
(E, F) As (C, D), for movement periods.

The first component carries much more variance in L2/3 than L5 during stationary
periods, which is the sense in which L2/3 spontaneous activity is
lower-dimensional.

Inputs
------
spontaneous-movement-svca-somas/roi-pixel-zScoredRawSignal/*_SVCA_spontaneous.npz
    One file per session: the reliable variance of each shared variance
    component during movement (``movement_sneur``) and stationary
    (``non_movement_sneur``) periods, plus the session identifiers.

Usage
-----
    python -m plotting.figure_3cf
"""

import glob
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import sciplotlib.style as splstyle

from . import config


SVCA_FOLDER = config.data_path(
    'spontaneous-movement-svca-somas', 'roi-pixel-zScoredRawSignal',
)

# Behavioural state -> the array holding that state's spectrum, and the panel
# titles used in the paper
STATES = [
    ('Stationary', 'non_movement_sneur'),
    ('Movement', 'movement_sneur'),
]

Y_LABEL = 'Fraction variance within\nspontaneous subspace'

# Labelled decades on the log-log panels, as in the manuscript.  Note that the
# older standalone export in Dropbox
# (SVC_log_plot_w_fit_except_first_dim_frac_covariance_include_error_bar.svg)
# labels 10^-1, 10^-3 and 10^-5 instead; the assembled figure uses these.
Y_TICKS = [1e0, 1e-2, 1e-4]

# On the log axes of D and F the lower edge of the error band, mean - s.e.m.,
# falls to zero or below at many components -- 37 of 100 for L2/3 during
# movement -- and a log axis cannot draw those, so the band breaks into the
# downward spikes seen in the published panels.  Set this to a fraction, say
# 0.1, to hold the lower edge at that fraction of the mean instead, which makes
# the band a continuous ribbon at the cost of understating the error where it is
# clipped.  None reproduces the manuscript.
BAND_FLOOR_FRACTION = None

# Order the layers are drawn in: L5 last, so its points and fit sit on top of
# L2/3 where the two overlap.  Within each panel the original draws every layer's
# points, then every layer's error band over them, then every layer's fit, so
# each element type forms its own layer of the picture.
DRAW_ORDER = ['camkii', 'rbp4']

# Where each power-law exponent is written, in axes coordinates
ALPHA_TEXT_Y = {'camkii': 0.775, 'rbp4': 0.7}

# The L5 power law drawn in the published Figure 3F is the fit to the L5
# *stationary* spectrum, not the movement one: the list of spectra to fit in the
# original notebook repeats `rbp4_non_movement_sneur_vals_mean` where it means
# `rbp4_movement_sneur_vals_mean`, so the stationary curve is fitted twice.  That
# is why alpha = 1.27 appears for L5 in both panels; fitting the movement
# spectrum itself gives 1.22.
#
# `main()` writes the panel both ways: `figure_3df_svca_spectra_loglog` as
# published, and `..._corrected` with each panel fitted to its own spectrum.


def get_powerlaw(spectrum, trange):
    """
    Weighted least squares fit of a power law to a variance spectrum.

    Ported from neuropop's ``dimensionality.get_powerlaw``: fits
    ``log(spectrum) = -alpha * log(rank) + c`` over ``trange``, weighting each
    rank by 1/rank so the fit is not dominated by the long tail, and evaluates
    the fitted law over every rank.

    ``trange`` indexes the entries of ``spectrum`` that are fitted, and the rank
    each of those sits at is one higher.  Passing ``arange(1, n)`` therefore
    fits the spectrum from its second entry onwards, which is how the cvPCA
    panels drop the first dimension.
    """
    trange = np.asarray(trange).astype(int)
    y = np.log(np.abs(spectrum))[trange][:, np.newaxis]
    ranks = trange + 1
    weights = 1.0 / ranks.astype(np.float64)[:, np.newaxis]
    design = np.concatenate(
        (-np.log(ranks)[:, np.newaxis], np.ones((ranks.size, 1))), axis=1)
    coefs = np.linalg.solve(design.T @ (design * weights),
                            (weights * design).T @ y).flatten()

    all_ranks = np.arange(0, spectrum.size).astype(int) + 1
    all_design = np.concatenate(
        (-np.log(all_ranks)[:, np.newaxis], np.ones((spectrum.size, 1))),
        axis=1)
    return coefs[0], np.exp((all_design * coefs).sum(axis=1))


def load_spectra():
    """
    Read every session's SVCA variance spectra.

    Returns ``spectra[genotype][state]`` as a (sessions x components) array of
    spectra each normalised to sum to 1, and the number of mice per genotype.
    """
    paths = sorted(glob.glob(os.path.join(SVCA_FOLDER, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No SVCA files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (SVCA_FOLDER, config.DATA_ROOT))

    spectra = {g: {state: [] for state, _ in STATES}
               for g in config.GENOTYPE_ORDER}
    mice = {g: set() for g in config.GENOTYPE_ORDER}

    for path in paths:
        with np.load(path) as data:
            genotype = str(data['genotype'])
            mice[genotype].add(str(data['mouse_name']))
            for state, key in STATES:
                spectrum = data[key]
                spectra[genotype][state].append(spectrum / np.sum(spectrum))

    for genotype in spectra:
        for state in spectra[genotype]:
            spectra[genotype][state] = np.array(spectra[genotype][state])

    for genotype in config.GENOTYPE_ORDER:
        print('%s: %d sessions, %d mice'
              % (config.GENOTYPE_TO_LAYER[genotype],
                 len(spectra[genotype][STATES[0][0]]), len(mice[genotype])))

    return spectra, {g: len(m) for g, m in mice.items()}


def mean_and_sem(session_spectra, n_mice):
    """
    Mean spectrum over sessions, and its error bar.

    The error bar is the standard deviation over sessions divided by the square
    root of the number of *mice*, which is what the figure legend calls the
    standard error of the mean across mice.
    """
    return (np.mean(session_spectra, axis=0),
            np.std(session_spectra, axis=0) / np.sqrt(n_mice))


def plot_panels_ce(spectra, n_mice, save=True):
    """Panels C and E: the spectra on a linear y axis."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, 2, sharey=True)
        fig.set_size_inches(6, 3)

        for ax, (state, _) in zip(axs, STATES):
            stats = {genotype: mean_and_sem(spectra[genotype][state],
                                            n_mice[genotype])
                     for genotype in DRAW_ORDER}
            dims = np.arange(1, len(stats[DRAW_ORDER[0]][0]) + 1)

            # Both curves first, then both error bands over them
            for genotype in config.GENOTYPE_ORDER:
                ax.plot(dims, stats[genotype][0],
                        color=config.GENOTYPE_COLORS[genotype])
            for genotype in DRAW_ORDER:
                mean, sem = stats[genotype]
                ax.fill_between(dims, mean - sem, mean + sem,
                                color=config.GENOTYPE_COLORS[genotype],
                                alpha=0.3, lw=0)

                print('Figure 3%s %s: first component carries %.1f%% of variance'
                      % ('C' if state == 'Stationary' else 'E',
                         config.GENOTYPE_TO_LAYER[genotype], mean[0] * 100))

            ax.set_title(state, size=11)
            ax.set_xlabel('Spontaneous dimension', size=11)
            ax.set_xscale('log')

        axs[0].set_ylabel(Y_LABEL, size=11)

    if save:
        config.save_fig(fig, name='figure_3ce_svca_spectra',
                        subfolder='figure_3')

    return fig


def plot_panels_df(spectra, n_mice, reproduce_published=True, save=True):
    """
    Panels D and F: the same spectra on log-log axes, with power-law fits.

    With ``reproduce_published``, the L5 curve of the movement panel is fitted to
    the stationary spectrum, as in the paper; see the note above.
    """
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, 2, sharex=True, sharey=True)
        fig.set_size_inches(6, 3)

        for ax, (state, _) in zip(axs, STATES):
            stats = {genotype: mean_and_sem(spectra[genotype][state],
                                            n_mice[genotype])
                     for genotype in DRAW_ORDER}
            dims = np.arange(1, len(stats[DRAW_ORDER[0]][0]) + 1)

            # Both sets of points first, so that L5 sits over L2/3
            for genotype in DRAW_ORDER:
                ax.scatter(dims, stats[genotype][0],
                           color=config.GENOTYPE_COLORS[genotype],
                           s=10, alpha=0.8, lw=0)

            # Then both error bands, over the points.  They start at the second
            # component, which is where the power law is fitted from.
            for genotype in DRAW_ORDER:
                mean, sem = stats[genotype]
                lower = mean - sem
                # Components whose mean is itself non-positive cannot be drawn
                # on a log axis at all, so the ribbon is broken there rather
                # than plunging off the bottom of the panel.
                drawable = mean > 0
                if BAND_FLOOR_FRACTION is not None:
                    floor = np.where(drawable, mean * BAND_FLOOR_FRACTION, 0.0)
                    n_clipped = int(np.sum(drawable[1:] & (lower[1:] < floor[1:])))
                    lower = np.where(drawable, np.maximum(lower, floor), np.nan)
                    print('  %s %s: band clipped at %g of the mean for %d of %d '
                          'components, undrawable at %d'
                          % (state, config.GENOTYPE_TO_LAYER[genotype],
                             BAND_FLOOR_FRACTION, n_clipped, len(dims) - 1,
                             int(np.sum(~drawable[1:]))))
                ax.fill_between(dims[1:], lower[1:], (mean + sem)[1:],
                                where=drawable[1:],
                                color=config.GENOTYPE_COLORS[genotype],
                                alpha=0.15, lw=0)

            # Then the fits, on top of everything
            for genotype in DRAW_ORDER:
                mean, _ = stats[genotype]
                fitted_state = state
                if (reproduce_published
                        and genotype == 'rbp4' and state == 'Movement'):
                    fitted_state = 'Stationary'
                fitted_mean, _ = mean_and_sem(spectra[genotype][fitted_state],
                                              n_mice[genotype])

                tail = fitted_mean[1:]
                alpha, y_pred = get_powerlaw(tail, np.arange(0, len(tail)))
                # y_pred[i] is the fitted value at rank i+1 within the tail, so
                # the line is drawn from rank 2 onwards to line up with it
                ranks = np.arange(1, len(tail) + 1)
                ax.plot(ranks[1:], y_pred[1:],
                        color=config.GENOTYPE_COLORS[genotype])
                ax.text(0.7, ALPHA_TEXT_Y[genotype],
                        r'$\alpha = %.2f$' % alpha,
                        color=config.GENOTYPE_COLORS[genotype],
                        transform=ax.transAxes)

                own_alpha, _ = get_powerlaw(mean[1:], np.arange(0, len(mean) - 1))
                note = ('' if fitted_state == state
                        else '  [drawn from the %s spectrum; this panel'
                             "'s own alpha is %.2f]" % (fitted_state.lower(),
                                                        own_alpha))
                print('Figure 3%s %s: alpha = %.4f%s'
                      % ('D' if state == 'Stationary' else 'F',
                         config.GENOTYPE_TO_LAYER[genotype], alpha, note))

            ax.set_title(state, size=11)
            ax.set_xlabel('Spontaneous dimension', size=11)

        axs[0].set_ylabel(Y_LABEL, size=11)
        axs[0].set_xscale('log')
        axs[0].set_yscale('log')
        # Three labelled decades and no minor ticks on the value axis, as in the
        # published panels; the axes share their y scale so setting one is enough
        axs[0].set_yticks(Y_TICKS)
        axs[0].yaxis.set_minor_locator(mticker.NullLocator())

    if save:
        name = 'figure_3df_svca_spectra_loglog'
        if not reproduce_published:
            name += '_corrected'
        config.save_fig(fig, name=name, subfolder='figure_3')

    return fig


def main():
    spectra, n_mice = load_spectra()
    plot_panels_ce(spectra, n_mice)
    plot_panels_df(spectra, n_mice, reproduce_published=True)
    plot_panels_df(spectra, n_mice, reproduce_published=False)


if __name__ == '__main__':
    main()
