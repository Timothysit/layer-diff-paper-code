"""
Figure S10: decoding the video identity across stationary and movement trials.

A decoder is trained on trials of one behavioural state and tested either on
held-out trials of the same state or on trials of the other one, so that the
cross-state condition asks whether the visual code itself is preserved when the
animal moves.

(A) Schematic of the three train / test conditions.  Trials of each state are
    split in half; the decoder is trained on the first half and tested on the
    second half of the same state (stat -> stat, mov -> mov) or on the other
    state (stat -> mov).
(B) Video identity projected onto the first two linear discriminant axes, for
    one example L2/3 and one example L5 session, in each of the three
    conditions.  Colour is video identity; the three videos separate more
    cleanly in L2/3, most visibly in the cross-state condition.
(C) Decoding accuracy against the number of subsampled neurons, for each
    condition.  Shading is the standard error over sessions, the dashed line is
    chance (one of seven videos), and the black bar marks subsample sizes at
    which the layers differ.

Inputs
------
decoding_results/L2_SVMC10_200_Repeats/*.npz
    One file per session per subsample size: the accuracy of each train / test
    condition, the number of neurons subsampled, and the session identifiers.
decoding_results/LDA_example_three_classes/*_n150.npz
    The two example sessions of panel B: the discriminant projections of each
    trial in each condition, and that trial's video identity.

Usage
-----
    python -m plotting.figure_s10
"""

import glob
import os

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config


SUBSAMPLE_FOLDER = config.data_path(
    'decoding_results', 'L2_SVMC10_200_Repeats')
LDA_EXAMPLE_FOLDER = config.data_path(
    'decoding_results', 'LDA_example_three_classes')

# The three train / test conditions, as they are named in the npz files
CONDITIONS = [
    ('nmov_to_nmov_decoding', r'Stationary $\rightarrow$ stationary'),
    ('mov_to_mov_decoding', r'Movement $\rightarrow$ movement'),
    ('nmov_to_mov_decoding', r'Stationary $\rightarrow$ movement'),
]

# Seven videos were shown, so a decoder guessing at random is right one time in
# seven; panel C draws this as a dashed line.
CHANCE_LEVEL = 1 / 7

# Example sessions of panel B, and the trial labels their projections are drawn
# with.  The published panel is drawn from the 150-cell subsample -- see the
# note in ``load_lda_examples``.
LDA_EXAMPLES = [
    ('camkii', 'TS035_2023-06-10_2_decoding_results_n150.npz', 'L2/3'),
    ('rbp4', 'TS037_2023-07-15_5_decoding_results_n150.npz', 'L5'),
]

# The projection keys of each condition, and which trial labels index them
LDA_KEYS = [
    ('nmov_nmov_projections', 'y_nmov'),
    ('mov_mov_projections', 'y_mov'),
    ('nmov_mov_projections', 'y_mov'),
]

# One colour per video identity, as in the published panel
VIDEO_COLORS = ['#2F6DF6', '#F25C54', '#F6AA1C']

SIG_THRESHOLD = 0.05


def load_subsample_results(folder=None):
    """
    One row per session per subsample size, with the accuracy of each condition.

    Each npz holds a single accuracy per condition, stored as a 1 x 1 matrix
    because the same analysis can decode from several time windows at once; the
    published panels decode one window, 0 to 4 s after video onset.
    """
    folder = folder or SUBSAMPLE_FOLDER
    paths = sorted(glob.glob(os.path.join(folder, '*.npz')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No npz files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))

    rows = []
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            row = {condition: float(np.mean(data[condition]))
                   for condition, _ in CONDITIONS}
            row['n_neurons'] = float(data['num_neurons'])
            row['genotype'] = str(data['genotype'])
            for key in ['subject', 'exp_date', 'exp_num']:
                row[key] = str(data[key])
            rows.append(row)

    df = pd.DataFrame(rows)
    print('Loaded %d sessions x %d subsample sizes'
          % (df.groupby(['subject', 'exp_date', 'exp_num']).ngroups,
             df['n_neurons'].nunique()))
    return df


def load_lda_examples(folder=None):
    """
    The discriminant projections of the two example sessions of panel B.

    Note on the subsample size.  The published panel labels both rows '25
    cells', but its axes match the 150-cell files and not the 25-cell ones: for
    TS035 exp 2 the 150-cell projections span -5.9 to 3.3 on the first
    discriminant against the panel's -5 to 0 ticks, while the 25-cell
    projections span -662 to 404.  The 150-cell files are the ones read here,
    since they are what reproduces the panel.
    """
    folder = folder or LDA_EXAMPLE_FOLDER
    examples = []
    for genotype, filename, layer in LDA_EXAMPLES:
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                'Example session %s not found in %s\n'
                'Download the analysis intermediates from figshare and unpack '
                'them into %s, or point LAYER_DIFF_DATA at your copy.'
                % (filename, folder, config.DATA_ROOT))
        with np.load(path, allow_pickle=True) as data:
            examples.append(dict(
                genotype=genotype,
                layer=layer,
                n_neurons=int(data['num_neurons']),
                projections={key: data[key] for key, _ in LDA_KEYS},
                labels={label: data[label] for _, label in LDA_KEYS},
            ))
    return examples


def plot_panel_a(save=True):
    """Panel A: the train / test split the three conditions come from."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)
        ax.axis('off')

        ax.text(0.05, 0.75, 'Stationary trials', size=11, color='orange')
        ax.text(0.6, 0.75, 'Movement trials', size=11, color='brown')

        train_xy = (0.075, 0.6)
        test_stat_stat_xy = (0.075, 0.35)
        train_mov_xy = (0.625, 0.6)
        test_mov_mov_xy = (0.625, 0.35)

        ax.text(*train_xy, 'Train decoder', size=11)
        ax.text(*test_stat_stat_xy, 'Test decoder', size=11)
        ax.text(*train_mov_xy, 'Train decoder', size=11)
        ax.text(*test_mov_mov_xy, 'Test decoder', size=11)

        ax.text(-0.3, 0.6, 'First half', size=11)
        ax.text(-0.35, 0.35, 'Second half', size=11)

        # One rounded box per quadrant of the split
        for x, y in [train_xy, test_stat_stat_xy, train_mov_xy, test_mov_mov_xy]:
            ax.add_patch(patches.FancyBboxPatch(
                (x - 0.08, y - 0.08), 0.5, 0.2,
                boxstyle='round,pad=0.02', linewidth=1,
                edgecolor='black', facecolor='none', clip_on=False,
            ))

        # Train -> test within the stationary trials
        ax.annotate(
            '', xy=(test_stat_stat_xy[0] + 0.15, test_stat_stat_xy[1] + 0.02),
            xytext=(train_xy[0] + 0.15, train_xy[1] - 0.02),
            arrowprops=dict(arrowstyle='->', lw=1.2))
        # Trained on stationary, tested on movement
        ax.annotate(
            '', xy=(test_mov_mov_xy[0], test_mov_mov_xy[1] + 0.04),
            xytext=(train_xy[0] + 0.32, train_xy[1] - 0.01),
            arrowprops=dict(arrowstyle='->', lw=1.2))
        # Train -> test within the movement trials
        ax.annotate(
            '', xy=(test_mov_mov_xy[0] + 0.15, test_mov_mov_xy[1] + 0.04),
            xytext=(train_mov_xy[0] + 0.15, train_mov_xy[1] - 0.01),
            arrowprops=dict(arrowstyle='->', lw=1.2))

        props = dict(boxstyle='round', facecolor='#90D5FF', alpha=1, lw=0)
        ax.text(0.1, 0.47, r'Stat$\rightarrow$Stat', size=10, bbox=props)
        ax.text(0.4, 0.47, r'Stat$\rightarrow$Mov', size=10, bbox=props)
        ax.text(0.68, 0.47, r'Mov$\rightarrow$Mov', size=10, bbox=props)

    if save:
        config.save_fig(fig, name='figure_s10a_decoding_schematic',
                        subfolder='figure_s10')

    return fig


def plot_panel_b(examples, save=True):
    """Panel B: discriminant projections of the two example sessions."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        # The three conditions of one session share a scale, as in the original,
        # but the two sessions do not: their discriminants differ by a factor of
        # three, so sharing down the columns would flatten the L5 row.
        fig, axs = plt.subplots(len(examples), len(LDA_KEYS),
                                sharex='row', sharey='row')
        fig.set_size_inches(9, 3)

        for row, example in enumerate(examples):
            for col, (proj_key, label_key) in enumerate(LDA_KEYS):
                ax = axs[row, col]
                projections = example['projections'][proj_key]
                labels = example['labels'][label_key]

                for video_id, color in enumerate(VIDEO_COLORS):
                    subset = np.where(labels == video_id)[0]
                    ax.scatter(projections[subset, 0], projections[subset, 1],
                               lw=1, color=color)

                if row == 0:
                    ax.set_title(CONDITIONS[col][1], size=11)

            # Each row is named for its layer, in that layer's colour
            axs[row, 0].set_ylabel(
                '%s\n(%d cells)' % (example['layer'], example['n_neurons']),
                size=11, labelpad=28,
                color=config.GENOTYPE_COLORS[example['genotype']])

        axs[-1, 0].set_xlabel('LDA dimension 1', size=11)
        # One axis label for the whole panel, outside the per-row layer labels
        fig.text(0.062, 0.5, 'LDA dimension 2', size=11, rotation=90,
                 va='center', ha='center')

    if save:
        config.save_fig(fig, name='figure_s10b_lda_example_projections',
                        subfolder='figure_s10')

    return fig


def plot_panel_c(df, save=True):
    """Panel C: decoding accuracy against the number of subsampled neurons."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(1, len(CONDITIONS), sharex=True, sharey=True)
        fig.set_size_inches(9, 3)

        subsample_sizes = np.sort(df['n_neurons'].unique())

        for ax, (condition, title) in zip(axs, CONDITIONS):
            for genotype in ['camkii', 'rbp4']:
                subset = df.loc[df['genotype'] == genotype]
                grouped = subset.groupby('n_neurons')[condition]
                mean = grouped.mean()
                # Spread over sessions, divided by the root of the number of
                # sessions contributing to each subsample size
                n_sessions = grouped.size()
                sem = grouped.std() / np.sqrt(n_sessions)

                ax.plot(mean.index, mean.values,
                        color=config.GENOTYPE_COLORS[genotype])
                ax.fill_between(mean.index, mean - sem, mean + sem,
                                color=config.GENOTYPE_COLORS[genotype],
                                alpha=0.3, lw=0)

            # Layer difference at each subsample size
            p_vals = np.array([
                sstats.ranksums(
                    df.loc[(df['genotype'] == 'camkii')
                           & (df['n_neurons'] == size)][condition].values,
                    df.loc[(df['genotype'] == 'rbp4')
                           & (df['n_neurons'] == size)][condition].values,
                )[1]
                for size in subsample_sizes
            ])
            significant = np.where(p_vals < SIG_THRESHOLD, 1.0, np.nan)
            ax.plot(subsample_sizes, significant * 0.7, color='black', lw=2)

            ax.axhline(CHANCE_LEVEL, linestyle='--', color='gray', lw=1)
            ax.set_title(title, size=11)

            sig_sizes = subsample_sizes[p_vals < SIG_THRESHOLD]
            print('Figure S10C %s' % title.replace(r'$\rightarrow$', '->'))
            print('  layers differ at %s cells'
                  % (', '.join('%g' % s for s in sig_sizes)
                     if len(sig_sizes) else 'no subsample size'))
            for genotype in ['camkii', 'rbp4']:
                largest = df.loc[(df['genotype'] == genotype)
                                 & (df['n_neurons'] == subsample_sizes[-1])]
                print('  %s at %g cells: %.3f (N = %d sessions)'
                      % (config.GENOTYPE_TO_LAYER[genotype],
                         subsample_sizes[-1], largest[condition].mean(),
                         len(largest)))

        axs[-1].text(7.5, 0.7, r'$p < 0.05$', size=11, ha='center', va='bottom')
        axs[0].set_xscale('log')
        axs[0].set_xlabel('Number of subsampled neurons', size=11)
        axs[0].set_ylabel('Video decoding accuracy', size=11)

    if save:
        config.save_fig(fig, name='figure_s10c_decoding_per_n_subsample',
                        subfolder='figure_s10')

    return fig


def main():
    plot_panel_a()
    plot_panel_b(load_lda_examples())
    plot_panel_c(load_subsample_results())


if __name__ == '__main__':
    main()
