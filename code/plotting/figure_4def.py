"""
Figure 4D-F: visual responses across all sessions.

(D) Cumulative distribution, over every recorded cell, of its mean response to
    video onset relative to its own pre-stimulus baseline.
(E) That response averaged within each session, by layer.
(F) The proportion of cells in each session whose activity increased after video
    onset, by layer.

Responses are stronger and more often positive in L2/3 than in L5.

Inputs
------
twop-vis-response/*_stim_response.csv
    One csv per session, one row per cell: ``vis_response``, the mean of
    (post-stimulus minus pre-stimulus) over the pre-stimulus mean, and
    ``noise``, the imaging noise level used to exclude poorly-imaged cells.

Usage
-----
    python -m plotting.figure_4def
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


RESPONSE_FOLDER = config.data_path('twop-vis-response')

# Panel D pools every cell; E and F drop poorly-imaged cells first
NOISE_THRESHOLD = 25

RESPONSE_BINS = np.linspace(-0.2, 0.5, 100)

METRIC_INFO = {
    'vis_response': dict(
        panel='E',
        label='Visual response \n (relative to baseline)',
        bracket_pos=0.3,
    ),
    'vis_response_pos': dict(
        panel='F',
        label='Proportion of neurons \n with increased activity',
        bracket_pos=1.025,
    ),
}


def load_responses():
    """Every cell's visual response, and the per-session means of both metrics."""
    paths = sorted(glob.glob(os.path.join(RESPONSE_FOLDER, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (RESPONSE_FOLDER, config.DATA_ROOT))

    cell_df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    cell_df['vis_response_pos'] = (cell_df['vis_response'] > 0).astype(float)

    session_df = cell_df.loc[cell_df['noise'] <= NOISE_THRESHOLD]
    session_df = session_df.groupby(['subject', 'exp_date', 'exp_num'])[
        list(METRIC_INFO)].mean().reset_index()
    session_df['mouseType'] = [config.SUBJECT_TO_GENOTYPE[subject]
                               for subject in session_df['subject']]

    print('%d cells over %d sessions; %d sessions survive the noise threshold'
          % (len(cell_df),
             cell_df.groupby(['subject', 'exp_date', 'exp_num']).ngroups,
             len(session_df)))
    return cell_df, session_df


def plot_panel_d(cell_df, save=True):
    """Panel D: the cumulative distribution over cells, by layer."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for genotype in ['camkii', 'rbp4']:
            # Every cell, without the noise threshold that panels E and F apply
            values = cell_df.loc[cell_df['genotype'] == genotype]['vis_response']
            counts, edges = np.histogram(values.values, bins=RESPONSE_BINS)
            ax.plot(edges[1:], np.cumsum(counts) / np.sum(counts),
                    color=config.GENOTYPE_COLORS[genotype])

            # A few cells have no response value; np.histogram leaves them out
            # of the counts, so they drop out of the curve as well
            print('Figure 4D %s: %d cells (%d without a response), '
                  'median %.4f, %d in range'
                  % (config.GENOTYPE_TO_LAYER[genotype], len(values),
                     int(values.isna().sum()), np.nanmedian(values),
                     int(np.sum(counts))))

        ax.set_ylabel('Cumulative distribution function', size=11)
        ax.set_xlabel('Visual response \n (relative to baseline)', size=11)

    if save:
        config.save_fig(fig, name='figure_4d_vis_response_cumulative',
                        subfolder='figure_4')

    return fig


def plot_panel_ef(session_df, metric, save=True):
    """Panel E or F: the per-session metric, by layer."""
    info = METRIC_INFO[metric]
    group_order = ['camkii', 'rbp4']
    values = {genotype: session_df.loc[session_df['mouseType'] == genotype][metric].values
              for genotype in group_order}

    _, p_val = sstats.ranksums(values['camkii'], values['rbp4'])
    print('Figure 4%s (%s): rank sum p = %.6f' % (info['panel'], metric, p_val))
    for genotype in group_order:
        vals = values[genotype]
        print('  %s: median %.4f, mean %.4f over %d sessions'
              % (config.GENOTYPE_TO_LAYER[genotype], np.median(vals),
                 np.mean(vals), len(vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()

        fig, ax = plot_utils.plot_boxplot(
            df=session_df,
            group_cond_name='mouseType',
            variable_name=metric,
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
            ax, p_val, bracket_pos=info['bracket_pos'], group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xlim([-0.25, 1.25])
        ax.set_xticklabels(['Layer 2/3', 'Layer 5'])
        ax.set_ylabel(info['label'], size=11)
        fig.set_size_inches(3 / 1.2, 4 / 1.2)

    if save:
        config.save_fig(fig, name='figure_4%s_%s_boxplot'
                                  % (info['panel'].lower(), metric),
                        subfolder='figure_4')

    return fig


def main():
    cell_df, session_df = load_responses()
    plot_panel_d(cell_df)
    for metric in METRIC_INFO:
        plot_panel_ef(session_df, metric)


if __name__ == '__main__':
    main()
