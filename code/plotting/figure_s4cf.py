"""
Figure S4C-F: how well motion energy can be predicted from neural activity.

(C) For the layer 2/3 example recording, the correlation between observed and
    predicted motion energy as a function of how far the activity is shifted in
    time relative to the movement.  The peak at zero shift is the linear-shift
    test: a prediction that survived any shift would be explained by slow drift
    rather than by movement itself.
(D) The same for the layer 5 example.
(E) The same curve for every recording, faint, with the mean over recordings on
    top, one panel per layer.
(F) The zero-shift value of each recording, by layer.

C and D are drawn from the whole population of each example recording, but E and
F use 750-cell subsets, averaged over 50 draws per recording.  The legend
describes E as "as in (C-D), for all sessions", which glosses over that; the
zero-shift values it gives (medians 0.49 in L2/3 and 0.54 in L5) only come out
of the subsets, and are lower than the whole-population values of 0.58 and 0.57.

Inputs
------
regress-movement/PCA-40/*.csv
    One row per time shift per recording: the fit of motion energy against the
    first 40 principal components of the whole population.
regress-movement/PCA-40-subset-neurons/use_coord/linear_shift/*.csv
    The same, for random subsets of cells, with a column for the subset size
    and one for the draw.

Usage
-----
    python -m plotting.figure_s4cf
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


FULL_POPULATION_FOLDER = config.data_path('regress-movement', 'PCA-40')
SUBSET_FOLDER = config.data_path(
    'regress-movement', 'PCA-40-subset-neurons', 'use_coord', 'linear_shift')

# E and F summarise subsets of this many cells, averaged over every draw
SUBSET_SIZE = 750

# The examples of panels A and B, carried through to C and D
EXAMPLES = [
    dict(subject='TS035', exp_date='2023-06-10', exp_num=3, genotype='camkii',
         panel='C'),
    dict(subject='TS020', exp_date='2022-07-04', exp_num=3, genotype='rbp4',
         panel='D'),
]

METRIC = 'pearsonr'

# The grey marker in C and D sits at the shift the example trace in A and B was
# drawn with
MARKER_SHIFT = -40
MARKER_OFFSET = 0.1


def load_folder(folder):
    paths = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def plot_panel_cd(example, save=True):
    """Panel C or D: the shift curve of one example recording."""
    shift_df = load_folder(FULL_POPULATION_FOLDER)
    session = shift_df.loc[(shift_df['subject'] == example['subject'])
                           & (shift_df['exp_date'] == example['exp_date'])
                           & (shift_df['exp_num'] == example['exp_num'])]
    session = session.sort_values('shift_sec')

    values = session[METRIC].values
    # The two marked shifts are indexed from the middle of the curve, so the
    # markers land on the same shifts the example traces were drawn with
    at_zero = values[len(values) // 2]
    at_shift = values[len(values) // 2 + MARKER_SHIFT]
    print('Figure S4%s %s %s %s: r = %.3f at zero shift, %.3f at shift %d'
          % (example['panel'], example['subject'], example['exp_date'],
             example['exp_num'], at_zero, at_shift, MARKER_SHIFT))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(6, 4)

        ax.plot(session['shift_sec'], values,
                color=config.GENOTYPE_COLORS[example['genotype']])
        ax.scatter(0, at_zero + MARKER_OFFSET, marker='v',
                   color=config.GENOTYPE_COLORS[example['genotype']])
        ax.scatter(MARKER_SHIFT, at_shift + MARKER_OFFSET, marker='v',
                   color='gray')

        ax.set_ylim([-0.4, 1])
        ax.set_xlabel('Motion activity shift (s)', size=11)
        ax.set_ylabel('Correlation coefficient')

    if save:
        config.save_fig(fig, name='figure_s4%s_movement_regression_shift_%s'
                                  % (example['panel'].lower(),
                                     example['genotype']),
                        subfolder='figure_s4')

    return fig


def load_subset_shift():
    """
    Shift curves from 750-cell subsets, one per recording.

    Each recording was subset 50 times; the draws are averaged together before
    anything else, so a recording contributes one curve.
    """
    shift_df = load_folder(SUBSET_FOLDER)
    shift_df = shift_df.loc[shift_df['subset_neuron_count'] == SUBSET_SIZE]
    per_session = (shift_df
                   .groupby(['subject', 'exp_date', 'exp_num', 'shift_sec'])
                   [METRIC].mean().reset_index())
    per_session['genotype'] = [config.SUBJECT_TO_GENOTYPE[subject]
                               for subject in per_session['subject']]
    return per_session


def plot_panel_e(per_session, save=True):
    """Panel E: every recording's shift curve, with the mean over recordings."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        # Not shared: the right panel drops its ticks, and sharing would take
        # the left panel's away with them
        fig, axs = plt.subplots(1, 2)
        fig.set_size_inches(6, 3.5)

        for ax, genotype in zip(axs, ['camkii', 'rbp4']):
            in_layer = per_session.loc[per_session['genotype'] == genotype]
            curves = []
            for _, session in in_layer.groupby(['subject', 'exp_date', 'exp_num']):
                session = session.sort_values('shift_sec')
                curves.append(session[METRIC].values)
                ax.plot(session['shift_sec'], session[METRIC],
                        color=config.GENOTYPE_COLORS[genotype], alpha=0.1,
                        lw=0.75)

            shifts = session.sort_values('shift_sec')['shift_sec'].values
            mean = np.mean(np.stack(curves), axis=0)
            ax.plot(shifts, mean, color=config.GENOTYPE_COLORS[genotype], lw=2)
            print('Figure S4E %s: %d recordings, mean peak r = %.3f at shift %g'
                  % (config.GENOTYPE_TO_LAYER[genotype], len(curves),
                     mean.max(), shifts[np.argmax(mean)]))

            ax.set_ylim([-0.35, 1.02])

        axs[1].spines['left'].set_visible(False)
        axs[1].set_yticks([])
        axs[0].set_ylabel('Correlation coefficient', size=11)
        axs[0].set_xlabel('Motion activity shift (s)', size=11)
        axs[0].set_title('Camkii layer 2/3 soma', size=11,
                         color=config.GENOTYPE_COLORS['camkii'])
        axs[1].set_title('Rbp4 layer 5 soma', size=11,
                         color=config.GENOTYPE_COLORS['rbp4'])
        fig.tight_layout()

    if save:
        config.save_fig(fig, name='figure_s4e_movement_regression_shift_traces',
                        subfolder='figure_s4')

    return fig


def plot_panel_f(per_session, save=True):
    """Panel F: the zero-shift value of each recording, by layer."""
    zero_shift = per_session.loc[per_session['shift_sec'] == 0]
    group_order = ['camkii', 'rbp4']
    values = {genotype: zero_shift.loc[zero_shift['genotype'] == genotype][METRIC].values
              for genotype in group_order}

    _, p_val = sstats.ranksums(values['camkii'], values['rbp4'])
    print('Figure S4F: rank sum p = %.4f' % p_val)
    for genotype in group_order:
        print('  %s: %d recordings, median r = %.3f'
              % (config.GENOTYPE_TO_LAYER[genotype], len(values[genotype]),
                 np.median(values[genotype])))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=zero_shift,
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
            colors=['black', 'black'],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=0.9, group_pos=(0, 1),
            tick_length=0.02, text_offset=0.01, orientation='vertical',
        )

        ax.set_xticklabels(['L2/3', 'L5'])
        ax.set_ylabel('Correlation coefficient', size=11)
        ax.set_ylim([0, None])

    if save:
        config.save_fig(fig, name='figure_s4f_movement_regression_boxplot',
                        subfolder='figure_s4')

    return fig


def main():
    for example in EXAMPLES:
        plot_panel_cd(example)

    per_session = load_subset_shift()
    plot_panel_e(per_session)
    plot_panel_f(per_session)


if __name__ == '__main__':
    main()
