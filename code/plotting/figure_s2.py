"""
Figure S2: the linear-shift test applied to population coupling.

Population coupling is a correlation between a cell and the rate of the
population it belongs to, and both signals are slow, so some coupling is
expected even between unrelated traces.  The control is the same one Figure S1
uses for movement correlation: recompute the coupling with the cell shifted in
time, and ask whether the value at zero shift stands out against the values at
every other shift.

(A) Every cell's coupling as a function of time shift, for one example session
    per layer and each behavioural state.  Cells are sorted by their coupling at
    zero shift, which is the red line down the middle of each heatmap; away from
    it the coupling collapses.
(B) The mean coupling of each session in each state, beside the mean over the
    shifted versions of the same session.  The shifted values sit near zero in
    both layers, while the unshifted ones keep the layer difference Figure 2
    reports: L2/3 falls from stationary to movement and L5 rises.

Every one of the 34 sessions has a zero-shift mean above all 199 shifted values
in both states, which the script checks and prints.  Note that the published
legend describes this as "all 99 shifts in each direction", giving p = 0.01;
the shift axis actually runs from -100 to 99 bins, so 199 shifts are available
and the bound the data supports is p = 1/200.

Inputs
------
pop-coupling-shift/pop_coupling_shift_summary.csv
    One row per session per shift per state: the coupling averaged over the
    cells of that session.
pop-coupling-shift/*_pop_coupling_shift.npz
    The two example sessions of panel A, as cells x shifts matrices with the
    cells already sorted.  Both are written by
    ``code/analysis/extract_pop_coupling_shifts.py``.

Usage
-----
    python -m plotting.figure_s2
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sciplotlib.style as splstyle

from . import config


SHIFT_FOLDER = config.data_path('pop-coupling-shift')
SUMMARY_TABLE = 'pop_coupling_shift_summary.csv'

# Panel A: one example session per layer, drawn as the columns of the panel
EXAMPLES = [
    ('camkii', 'camkii_TS021_2022-08-24_1_pop_coupling_shift.npz', 'L2/3'),
    ('rbp4', 'rbp4_TS020_2022-07-04_3_pop_coupling_shift.npz', 'L5'),
]

# Behavioural states, drawn as the rows of panel A and the pairs of panel B
STATES = [('stationary', 'Stationary'), ('movement', 'Movement')]

COUPLING_VLIM = 1
SCALE_BAR_CELLS = 500

# Panel B lays out four pairs of positions along the x axis: each layer's
# sessions, then the same sessions' shifted versions
PANEL_B_POSITIONS = {
    ('camkii', 'original'): (0, 1),
    ('camkii', 'shuffled'): (1.5, 2.5),
    ('rbp4', 'original'): (3, 4),
    ('rbp4', 'shuffled'): (4.5, 5.5),
}

# Where each of those four groups is named, in axis coordinates
PANEL_B_LABELS = [
    ('camkii', 'L2/3', 0.5, 0.72),
    ('camkii', 'L2/3 \n shuffled', 2.0, 0.12),
    ('rbp4', 'L5', 3.5, 0.47),
    ('rbp4', 'L5 \n shuffled', 5.0, 0.12),
]

FAINT = 0.2
THICK_LW = 2
THIN_LW = 1


def load_summary(folder=None):
    """The per-session, per-shift mean coupling behind panel B."""
    folder = folder or SHIFT_FOLDER
    path = os.path.join(folder, SUMMARY_TABLE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            'No summary table at %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or rebuild it with '
            'code/analysis/extract_pop_coupling_shifts.py'
            % (path, config.DATA_ROOT))
    return pd.read_csv(path)


def load_examples(folder=None):
    """The two example sessions of panel A."""
    folder = folder or SHIFT_FOLDER
    examples = []
    for genotype, filename, label in EXAMPLES:
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                'Example session %s not found in %s\n'
                'Download the analysis intermediates from figshare and unpack '
                'them into %s, or rebuild it with '
                'code/analysis/extract_pop_coupling_shifts.py'
                % (filename, folder, config.DATA_ROOT))
        with np.load(path, allow_pickle=True) as data:
            examples.append(dict(
                genotype=genotype,
                label=label,
                shift_seconds=data['shift_seconds'],
                coupling={state: data['pop_coupling_%s' % state]
                          for state, _ in STATES},
            ))
    return examples


def session_values(summary):
    """
    One number per session per state, unshifted and shifted.

    The unshifted value is the mean coupling over cells at zero shift; the
    shifted value averages that same quantity over every other shift.
    """
    unshifted = summary.loc[summary['shift'] == 0]
    shifted = summary.loc[summary['shift'] != 0]

    keys = ['subject', 'exp_date', 'exp_num', 'genotype', 'state']
    values = unshifted.groupby(keys)['mean_pop_coupling'].mean().rename(
        'original').reset_index()
    values = values.merge(
        shifted.groupby(keys)['mean_pop_coupling'].mean().rename(
            'shuffled').reset_index(),
        on=keys)
    return values


def report_shift_test(summary):
    """Check the claim that no shift reaches the unshifted value."""
    keys = ['subject', 'exp_date', 'exp_num', 'genotype']
    n_shifts = (summary['shift'] != 0).sum() // summary.groupby(
        keys + ['state']).ngroups

    exceeds = 0
    total = 0
    for _, session in summary.groupby(keys):
        total += 1
        beats_every_shift = all(
            session.loc[(session['state'] == state) & (session['shift'] == 0),
                        'mean_pop_coupling'].iloc[0]
            > session.loc[(session['state'] == state) & (session['shift'] != 0),
                          'mean_pop_coupling'].max()
            for state, _ in STATES)
        exceeds += beats_every_shift

    print('Figure S2: %d of %d sessions have a zero-shift mean above all %d '
          'shifts, in both states' % (exceeds, total, n_shifts))
    print('  that bounds the p-value at 1/%d = %.4f'
          % (n_shifts + 1, 1 / (n_shifts + 1)))


def plot_panel_a(examples, save=True):
    """Panel A: coupling against time shift, cell by cell."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(len(STATES), len(examples))

        for column, example in enumerate(examples):
            shifts = example['shift_seconds']
            for row, (state, _) in enumerate(STATES):
                coupling = example['coupling'][state]
                n_cells = coupling.shape[0]

                image = axs[row, column].imshow(
                    coupling, extent=[shifts[0], shifts[-1], 1, n_cells],
                    aspect='auto', vmin=-COUPLING_VLIM, vmax=COUPLING_VLIM,
                    cmap='bwr')
                axs[row, column].set_ylim([1, n_cells])

            axs[0, column].set_title(
                example['label'], size=11,
                color=config.GENOTYPE_COLORS[example['genotype']])

        for ax in axs.flatten():
            ax.set_yticks([])
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
        for ax in [axs[0, 0], axs[0, 1], axs[1, 1]]:
            ax.set_xticks([])

        axs[1, 0].set_xlabel('Time shift (s)', size=11)
        for row, (_, title) in enumerate(STATES):
            axs[row, 0].set_ylabel(title, size=11)
            # A scale bar in place of a cell axis, drawn just outside the left
            # edge of the heatmap
            bar_x = examples[0]['shift_seconds'][0] * 1.05
            axs[row, 0].plot([bar_x] * 2, [0, SCALE_BAR_CELLS], lw=2,
                             clip_on=False, color='black')
            axs[row, 0].text(bar_x * 1.1, SCALE_BAR_CELLS / 2,
                             '%d cells' % SCALE_BAR_CELLS, size=11,
                             rotation=90, va='center', ha='center',
                             clip_on=False)

        colorbar_ax = fig.add_axes([0.94, 0.15, 0.02, 0.7])
        colorbar = fig.colorbar(image, colorbar_ax)
        colorbar.ax.set_ylabel('Population coupling index', size=11)
        colorbar.ax.set_yticks([-1, 0, 1])

    if save:
        config.save_fig(fig, name='figure_s2a_pop_coupling_shift_heatmap',
                        subfolder='figure_s2')

    return fig


def plot_panel_b(values, save=True):
    """Panel B: each session's coupling, unshifted beside shifted."""
    for genotype in ['camkii', 'rbp4']:
        for state, title in STATES:
            subset = values.loc[(values['genotype'] == genotype)
                                & (values['state'] == state)]
            print('Figure S2B %s %s: %.3f unshifted, %.3f shifted '
                  '(N = %d sessions)'
                  % (config.GENOTYPE_TO_LAYER[genotype], title.lower(),
                     subset['original'].mean(), subset['shuffled'].mean(),
                     len(subset)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        keys = ['subject', 'exp_date', 'exp_num']
        for genotype in ['camkii', 'rbp4']:
            color = config.GENOTYPE_COLORS[genotype]
            subset = values.loc[values['genotype'] == genotype]

            # One faint line per session, joining its two behavioural states
            for _, session in subset.groupby(keys):
                for column in ['original', 'shuffled']:
                    ax.plot(
                        PANEL_B_POSITIONS[(genotype, column)],
                        [session.loc[session['state'] == state, column].iloc[0]
                         for state, _ in STATES],
                        color=color, lw=THIN_LW, alpha=FAINT)

            # And one solid line per group, the mean over sessions
            for column in ['original', 'shuffled']:
                ax.plot(
                    PANEL_B_POSITIONS[(genotype, column)],
                    [subset.loc[subset['state'] == state, column].mean()
                     for state, _ in STATES],
                    color=color, lw=THICK_LW)

        for genotype, text, x, y in PANEL_B_LABELS:
            ax.text(x, y, text, color=config.GENOTYPE_COLORS[genotype],
                    ha='center')

        ax.set_xticks(PANEL_B_POSITIONS[('camkii', 'original')])
        ax.set_xticklabels([title for _, title in STATES], rotation=-35)
        ax.set_ylabel('Population coupling index', size=11)

    if save:
        config.save_fig(fig, name='figure_s2b_pop_coupling_original_vs_shifted',
                        subfolder='figure_s2')

    return fig


def main():
    summary = load_summary()
    report_shift_test(summary)
    plot_panel_a(load_examples())
    plot_panel_b(session_values(summary))


if __name__ == '__main__':
    main()
