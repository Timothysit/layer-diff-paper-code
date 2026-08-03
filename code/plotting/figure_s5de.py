"""
Figure S5D-E: how reliable the sound-evoked movement is, by rig.

Sounds startle a mouse, and a startle the sound genuinely drives should repeat
the same way each time the sound is played.  Both panels quantify that as the
mean pairwise correlation of the movement traces across repeats.

(D) The three recording groups: the electrophysiology rig, and the two-photon
    rig in each mouse line.  Sound-evoked movement is far more reliable under
    the Neuropixels probe than under the microscope, and the two mouse lines do
    not differ -- the rig is what matters, not the animal.
(E) The test rig, with and without the microscope's background noise played
    over the sounds.  Adding the background alone collapses the reliability,
    which is why the sounds evoke so little movement in panel D's imaging
    groups.

Panel D compares the three groups pairwise with rank-sum tests across mice.
Panel E fits a linear mixed effects model over trials with a random intercept
per mouse, so it needs the `lme` dependency group:

    uv run --project .. --group lme python -m plotting.figure_s5de

Without it the mixed model is unavailable and panel E is drawn without its
p-value.

Note on the two-photon N.  Panel D averages the 34 selected sessions within each
mouse first, giving the 5 dots per mouse line that the published panel draws.
Panel E is one recording per mouse to begin with.

Note on panel E's inputs.  The original globs every csv in the folder, which
also picks up `movement_w_without_background_sound.csv` -- a per-trial table
with no `movement_corr` column at all.  Its 6144 rows contribute nothing: they
are dropped by the group means and by the mixed model, which gives the same
fit either way.  This script reads only the per-mouse correlation files.

Inputs
------
aud-movement-reliability/aud_movement_reliability.csv
    One row per recording: the reliability of the sound-evoked movement,
    averaged over sounds, for the electrophysiology and two-photon groups.
    Written by ``code/analysis/extract_aud_movement_reliability.py``.
background-sound-movement/*_movement_corr.csv
    One csv per mouse of the background-sound experiment, one row per sound per
    background condition: `movement_corr`, the same quantity measured in the
    test rig.

Usage
-----
    python -m plotting.figure_s5de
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


AUD_MOVEMENT_CSV = config.data_path(
    'aud-movement-reliability', 'aud_movement_reliability.csv')
BACKGROUND_SOUND_FOLDER = config.data_path('background-sound-movement')

# Sound -1 is the no-sound condition of the background-sound experiment
BACKGROUND_NO_SOUND = -1

# The three groups of panel D, in the order they are drawn
PANEL_D_GROUPS = ['ephys', 'camkii', 'rbp4']
PANEL_D_LABELS = ['Ephys', '2P-Camkii', '2P-Rbp4']
PANEL_D_COLORS = ['black', 'gray', 'gray']

# Which pairs get a bracket in panel D, and at what height
PANEL_D_BRACKETS = [
    ('ephys', 'camkii', (0, 1), 0.6),
    ('ephys', 'rbp4', (0, 2), 0.65),
    ('camkii', 'rbp4', (1, 2), 0.45),
]


def load_rig_reliability():
    """One row per mouse: sound-evoked movement reliability, by recording group."""
    df = pd.read_csv(AUD_MOVEMENT_CSV)

    # The two-photon mice contributed several sessions each; average within mouse
    twop = df.loc[df['modality'] == 'twop']
    twop = twop.groupby(['subject', 'genotype'])['audMovementCorr'].mean().reset_index()
    twop = twop.rename(columns={'genotype': 'group'})

    ephys = df.loc[df['modality'] == 'ephys'][['subject', 'audMovementCorr']].copy()
    ephys['group'] = 'ephys'

    return pd.concat([ephys, twop], ignore_index=True)


def load_background_sound():
    """Per-trial movement reliability in the test rig, with and without background."""
    paths = sorted(glob.glob(os.path.join(BACKGROUND_SOUND_FOLDER,
                                          '*_movement_corr.csv')))
    if not paths:
        raise FileNotFoundError(
            'No *_movement_corr.csv files found in %s' % BACKGROUND_SOUND_FOLDER)

    df = pd.concat([pd.read_csv(x) for x in paths], ignore_index=True)
    return df.loc[df['audio'] != BACKGROUND_NO_SOUND]


def fit_background_lme(df):
    """
    Effect of the background sound on movement reliability, over trials, with a
    random intercept per mouse.  Returns None if pymer4 is unavailable.
    """
    try:
        from pymer4.models import Lmer
    except ImportError:
        print('  pymer4 not installed -- run with --group lme for the p-value')
        return None

    model = Lmer('movement_corr ~ background + audio + (1 | subject)', data=df)
    results = model.fit()
    # The background term is the second row of the fixed effects table
    return float(sstats.t.sf(np.abs(results['T-stat'].iloc[1]),
                             results['DF'].iloc[1]) * 2)


def plot_panel_d(df, save=True):
    """Boxplot of the three recording groups, with all three pairwise tests."""
    values = {group: df.loc[df['group'] == group]['audMovementCorr'].values
              for group in PANEL_D_GROUPS}

    print('Figure S5D (sound-evoked movement reliability, by rig)')
    for group, label in zip(PANEL_D_GROUPS, PANEL_D_LABELS):
        print('  %-10s N = %d mice, median %.4f'
              % (label, len(values[group]), np.median(values[group])))

    p_vals = {}
    for group_a, group_b, _, _ in PANEL_D_BRACKETS:
        _, p_val = sstats.ranksums(values[group_a], values[group_b])
        p_vals[(group_a, group_b)] = p_val
        print('  rank sum %s vs %s: p = %.4f  (%s)'
              % (group_a, group_b, p_val, plot_utils.p_val_to_stars(p_val)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(3, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=df,
            group_cond_name='group',
            variable_name='audMovementCorr',
            box_colors=PANEL_D_COLORS,
            group_name_order=PANEL_D_GROUPS,
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        # The ephys dots are drawn on a black box, so they take a white edge
        ax.scatter(np.repeat(0, len(values['ephys'])), values['ephys'],
                   s=8, lw=1, color='black', edgecolor='white', zorder=10)
        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[values['camkii'], values['rbp4']],
            colors=['gray', 'gray'],
            group_pos=(1, 2),
            orientation='vertical',
        )

        for group_a, group_b, group_pos, bracket_pos in PANEL_D_BRACKETS:
            plot_utils.add_significance_bracket(
                ax, p_vals[(group_a, group_b)],
                bracket_pos=bracket_pos, group_pos=group_pos,
                tick_length=0.01, text_offset=0.0025, orientation='vertical',
            )

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(PANEL_D_LABELS)
        ax.set_ylabel('Auditory movement reliability', size=11)

    if save:
        config.save_fig(fig, name='figure_s5d_movement_reliability_by_rig',
                        subfolder='figure_s5')

    return fig, ax, p_vals


def plot_panel_e(df, save=True):
    """Boxplot of the test rig with and without the simulated background noise."""
    mean_df = df.groupby(['subject', 'background'])['movement_corr'].mean().reset_index()
    no_background = mean_df.loc[mean_df['background'] == 0]['movement_corr'].values
    background = mean_df.loc[mean_df['background'] == 1]['movement_corr'].values

    p_val = fit_background_lme(df)

    print('Figure S5E (test rig, with and without background sound)')
    print('  N = %d mice, %d trials' % (len(no_background), len(df)))
    print('  median reliability %.4f (sound), %.4f (+ background)'
          % (np.median(no_background), np.median(background)))
    if p_val is not None:
        print('  mixed effects background term p = %.3g  (%s)'
              % (p_val, plot_utils.p_val_to_stars(p_val)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        fig, ax = plot_utils.plot_boxplot(
            df=mean_df,
            group_cond_name='background',
            variable_name='movement_corr',
            box_colors=['black', 'gray'],
            group_name_order=[0, 1],
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        ax.scatter(np.repeat(0, len(no_background)), no_background,
                   s=8, lw=1, color='black', edgecolor='white', zorder=10)
        ax.scatter(np.repeat(1, len(background)), background,
                   s=8, lw=1, color='gray', edgecolor='black', zorder=10)

        if p_val is not None:
            plot_utils.add_significance_bracket(
                ax, p_val, bracket_pos=0.85, group_pos=(0, 1),
                tick_length=0.01, text_offset=0.01, orientation='vertical',
            )

        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Sound', '+ background'], size=11)
        ax.set_ylabel('Movement reliability', size=11)

    if save:
        config.save_fig(fig, name='figure_s5e_movement_reliability_background',
                        subfolder='figure_s5')

    return fig, ax, p_val


def main():
    plot_panel_d(load_rig_reliability())
    plot_panel_e(load_background_sound())


if __name__ == '__main__':
    main()
