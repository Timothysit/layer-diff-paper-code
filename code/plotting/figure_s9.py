"""
Figure S9: predicting activity from the visual stimulus and from movement.

Each cell's activity is fitted by ridge regression from the video onsets, from
videographic motion energy, or from both, and scored on held-out time.  Panels D
and E ask a narrower question: a visual model fitted on stationary trials only
is tested either on other stationary trials or on movement trials, so that the
drop between the two measures how much movement disturbs the visual code.

(A) One example session per layer: the recorded activity beside the activity
    predicted by each model, over the same 50 s window.  Cells are ordered by
    Rastermap and the ordering is shared across the four rasters of a row.
(B) Explained variance of the movement-only and visual-only models as a
    fraction of the full model's, averaged over cells and then over sessions.
    Shading is the standard error over sessions.
(C) Schematic of the stationary-trained visual model and its two test sets.
(D) That model's explained variance on held-out stationary trials against its
    explained variance on movement trials.  Small dots are sessions, large dots
    the mean of each layer.
(E) The difference between the two, by layer.  L5 loses explained variance on
    movement trials while L2/3 does not.

Panels B, D and E use all cells passing the imaging-noise threshold; panels D
and E additionally drop cells the model does not fit at all on the trials it was
trained for, i.e. those with a negative stationary-to-stationary score.

Inputs
------
example-regression-raster/*.npz
    The two example sessions of panel A, reduced from the regression output by
    ``code/analysis/extract_regression_example_rasters.py``.
regression_results/*.csv
    One csv per session, one row per cell: the held-out explained variance of
    the visual-only, movement-only and full models, and the cell's noise level.
regression_results/stationary_movement_split/*.csv
    One csv per session, one row per cell: the explained variance of the visual
    model trained on one behavioural state and tested on each of the two.

Usage
-----
    python -m plotting.figure_s9
"""

import glob
import os
import warnings

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import plot_utils


RASTER_FOLDER = config.data_path('example-regression-raster')
REGRESSION_FOLDER = config.data_path('regression_results')
SPLIT_FOLDER = config.data_path('regression_results',
                                'stationary_movement_split')

# Panel A: the four rasters of each row, and the npz key each is drawn from
RASTER_COLUMNS = [
    ('activity', 'Data'),
    ('prediction_vis', 'Vis model'),
    ('prediction_mov', 'Mov model'),
    ('prediction_vis_and_mov', 'Vis + Mov model'),
]

# Panel A example sessions, in the order the rows are drawn
RASTER_SESSIONS = [
    ('camkii', 'camkii_TS035_2023-06-10_2_regression_raster.npz', 'L2/3 cells'),
    ('rbp4', 'rbp4_TS020_2022-07-04_5_regression_raster.npz', 'L5 cells'),
]

RASTER_VLIM = 2
SCALE_BAR_SECONDS = 10

# Panel B: the three models along the x axis, in the order they are drawn
MODEL_COLUMNS = ['movement_only_cv', 'vid_only_cv', 'full_model_cv']
MODEL_LABELS = ['Mov', 'Vis', 'Vis + Mov']

# Panels D and E: the train -> test conditions of the stationary-trained model
STAT_TO_STAT = 'stat_stat_cv'
STAT_TO_MOV = 'stat_mov_cv'
DELTA_EV = 'stat_vs_mov_cv'


def load_raster_examples(folder=None):
    """The two example sessions of panel A."""
    folder = folder or RASTER_FOLDER
    examples = []
    for genotype, filename, label in RASTER_SESSIONS:
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                'Example session %s not found in %s\n'
                'Download the analysis intermediates from figshare and unpack '
                'them into %s, or rebuild it with '
                'code/analysis/extract_regression_example_rasters.py'
                % (filename, folder, config.DATA_ROOT))
        with np.load(path, allow_pickle=True) as data:
            examples.append(dict(
                genotype=genotype,
                label=label,
                time=data['time'],
                rasters={key: data[key] for key, _ in RASTER_COLUMNS},
            ))
    return examples


def load_csv_folder(folder, pattern='*.csv'):
    """Concatenate one csv per session into a single per-cell dataframe."""
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def load_model_comparison(folder=None):
    """
    Panel B: each session's explained variance relative to its full model.

    The three scores of a cell are divided by that cell's full-model score, so
    the full model sits at 1 by construction.  A ratio above 1 means a reduced
    model beat the full one on held-out time, which is noise and is clipped;
    cells the full model fits worse than the mean are dropped, since a ratio
    against a negative denominator does not mean anything.
    """
    folder = folder or REGRESSION_FOLDER
    paths = sorted(glob.glob(os.path.join(folder, '*.csv')))
    if len(paths) == 0:
        raise FileNotFoundError(
            'No csv files found in %s\n'
            'Download the analysis intermediates from figshare and unpack them '
            'into %s, or point LAYER_DIFF_DATA at your copy.'
            % (folder, config.DATA_ROOT))

    rows = []
    for path in paths:
        df = pd.read_csv(path)
        subset = df.loc[df['noise'] <= config.NOISE_THRESHOLD]

        # model x cell, each column divided by that cell's full model score
        scores = np.array([subset[column] for column in MODEL_COLUMNS])
        scores = scores / scores[-1, :]
        scores[scores > 1] = 1
        scores[scores < 0] = np.nan

        row = dict(zip(MODEL_LABELS, np.nanmean(scores, axis=1)))
        row['genotype'] = subset.iloc[0]['genotype']
        row['subject'] = subset.iloc[0]['subject']
        rows.append(row)

    return pd.DataFrame(rows)


def load_state_split(folder=None):
    """
    Panels D and E: the stationary-trained visual model, per session.

    Cells are kept if they pass the imaging-noise threshold and if the model
    explains any variance at all on the state it was trained for, then averaged
    within each session.
    """
    df = load_csv_folder(folder or SPLIT_FOLDER)
    df[DELTA_EV] = df[STAT_TO_MOV] - df[STAT_TO_STAT]

    subset = df.loc[(df['noise'] <= config.NOISE_THRESHOLD)
                    & (df[STAT_TO_STAT] > 0)]

    session_df = subset.groupby(
        ['subject', 'exp_date', 'exp_num', 'genotype']
    )[[STAT_TO_STAT, STAT_TO_MOV, DELTA_EV]].mean().reset_index()

    print('Figure S9D-E: %d cells over %d sessions after selection'
          % (len(subset), len(session_df)))
    return session_df


def plot_panel_a(examples, save=True):
    """Panel A: recorded and predicted activity for one session per layer."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, axs = plt.subplots(len(examples), len(RASTER_COLUMNS),
                                sharex=False, sharey=True)
        fig.set_size_inches(6, 3)

        for row, example in enumerate(examples):
            time = example['time']
            for col, (key, title) in enumerate(RASTER_COLUMNS):
                raster = example['rasters'][key]
                image = axs[row, col].imshow(
                    raster, vmin=-RASTER_VLIM, vmax=RASTER_VLIM, cmap='bwr',
                    aspect='auto',
                    extent=[time[0], time[-1], 1, raster.shape[0]])
                if row == 0:
                    axs[row, col].set_title(title, size=11)
                    colorbar_image = image

            for ax in axs[row, :]:
                ax.set_xlim([time[0], time[-1]])
                ax.set_ylim([1, example['rasters']['activity'].shape[0]])

            axs[row, 0].set_ylabel(example['label'], size=11)

        for ax in axs.flatten():
            ax.set_xticks([])
            ax.spines['bottom'].set_visible(False)

        # A scale bar in place of a time axis, as in the published panel
        bar_start = examples[-1]['time'][0] + 2
        axs[-1, 0].plot([bar_start, bar_start + SCALE_BAR_SECONDS], [0, 0],
                        clip_on=False, color='black')
        axs[-1, 0].text(bar_start, -150, '%d seconds' % SCALE_BAR_SECONDS,
                        size=11, clip_on=False)

        colorbar_ax = fig.add_axes([0.925, 0.3, 0.01, 0.4])
        colorbar = fig.colorbar(colorbar_image, colorbar_ax)
        colorbar.set_label('Activity (z-scored)', size=11)

    if save:
        config.save_fig(fig, name='figure_s9a_regression_example_raster',
                        subfolder='figure_s9')

    return fig


def lmer_layer_pvalue(session_df, metric):
    """
    p-value for the layer difference in one column, from a mixed effects model
    with a random intercept per mouse.

    Uses lme4 through pymer4, which is what the original analysis used.  That
    needs R with lme4 and a working rpy2; if it is unavailable this falls back
    to statsmodels and says so, since the two fits do not give identical
    p-values.
    """
    # Renamed so that the formula does not have to quote the column, which lme4
    # and patsy do differently
    fit_df = session_df.rename(columns={metric: 'metric'})

    try:
        from pymer4.models import Lmer
    except ImportError:
        warnings.warn(
            'pymer4 is not installed, so the layer comparison falls back to '
            'statsmodels MixedLM. The paper reports the lme4 fit; install it '
            'with `uv sync --group lme` (needs R with lme4, and R development '
            'headers for rpy2 to build).')
        import statsmodels.formula.api as smf

        model = smf.mixedlm('metric ~ genotype', fit_df,
                            groups=fit_df['subject']).fit()
        return model.pvalues['genotype[T.rbp4]'], 'statsmodels MixedLM'

    model_fit = Lmer('metric ~ genotype + (1 | subject)', data=fit_df).fit()
    # Two-sided t-test on the genotype term, with lme4's Satterthwaite dof
    p_val = sstats.t.sf(np.abs(model_fit['T-stat'].iloc[1]),
                        model_fit['DF'].iloc[1]) * 2
    return p_val, 'lme4 via pymer4'


def plot_panel_b(session_df, save=True):
    """Panel B: explained variance of each model relative to the full model."""
    for label in MODEL_LABELS[:-1]:
        camkii = session_df.loc[session_df['genotype'] == 'camkii'][label]
        rbp4 = session_df.loc[session_df['genotype'] == 'rbp4'][label]
        p_val, method = lmer_layer_pvalue(session_df, label)
        print('Figure S9B %s model: L2/3 %.3f, L5 %.3f, layer difference '
              'p = %.4f (%s)' % (label, camkii.mean(), rbp4.mean(),
                                 p_val, method))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        positions = np.arange(len(MODEL_LABELS))
        for genotype in ['camkii', 'rbp4']:
            subset = session_df.loc[session_df['genotype'] == genotype]
            mean = subset[MODEL_LABELS].mean().values
            sem = (subset[MODEL_LABELS].std().values
                   / np.sqrt(len(subset)))

            ax.plot(positions, mean, lw=3,
                    color=config.GENOTYPE_COLORS[genotype])
            ax.fill_between(positions, mean - sem, mean + sem, lw=0, alpha=0.3,
                            color=config.GENOTYPE_COLORS[genotype])

        ax.set_ylabel('Explained variance \n relative to full model', size=11)
        ax.set_xticks(positions)
        ax.set_xticklabels(MODEL_LABELS)

    if save:
        config.save_fig(fig, name='figure_s9b_explained_variance_rel_full',
                        subfolder='figure_s9')

    return fig


def plot_panel_c(save=True):
    """Panel C: where the visual model is trained and where it is tested."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)
        ax.axis('off')

        ax.text(0.1, 0.675, 'Stationary trials', size=11, color='orange')
        ax.text(0.65, 0.675, 'Movement trials', size=11, color='brown')

        train_xy = (0.075, 0.6)
        test_stat_xy = (0.075, 0.35)
        test_mov_xy = (0.625, 0.4)

        ax.text(*train_xy, 'Train visual model', size=11)
        ax.text(*test_stat_xy, r'Test (stat $\rightarrow$ stat)', size=11)
        ax.text(*test_mov_xy, r'Test (stat $\rightarrow$ mov)', size=11)

        ax.text(-0.2, 0.5, 'First half', size=11)
        ax.text(-0.275, 0.25, 'Second half', size=11)

        # The movement box spans both halves: the model is never trained there,
        # so all of its trials are available as a test set
        for box_idx, (x, y) in enumerate([train_xy, test_stat_xy, test_mov_xy]):
            height, y_shift = (0.45, 0.225) if box_idx == 2 else (0.2, 0.175)
            ax.add_patch(patches.FancyBboxPatch(
                (x - 0.02, y - y_shift), 0.5, height,
                boxstyle='round,pad=0.02', linewidth=1,
                edgecolor='black', facecolor='none', clip_on=False,
            ))

        ax.annotate('', xy=(test_stat_xy[0] + 0.15, test_stat_xy[1] + 0.02),
                    xytext=(train_xy[0] + 0.15, train_xy[1] - 0.02),
                    arrowprops=dict(arrowstyle='->', lw=1.2))
        ax.annotate('', xy=(test_mov_xy[0], test_mov_xy[1] + 0.04),
                    xytext=(train_xy[0] + 0.32, train_xy[1] - 0.01),
                    arrowprops=dict(arrowstyle='->', lw=1.2))

    if save:
        config.save_fig(fig, name='figure_s9c_stat_to_mov_schematic',
                        subfolder='figure_s9')

    return fig


def plot_panel_d(session_df, save=True):
    """Panel D: stationary against movement explained variance, per session."""
    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(3, 3)

        for genotype in ['camkii', 'rbp4']:
            subset = session_df.loc[session_df['genotype'] == genotype]
            color = config.GENOTYPE_COLORS[genotype]
            ax.scatter(subset[STAT_TO_STAT], subset[STAT_TO_MOV],
                       color=color, s=3)
            ax.scatter(subset[STAT_TO_STAT].mean(), subset[STAT_TO_MOV].mean(),
                       color=color, s=50)

            print('Figure S9D %s: stat -> stat %.4f, stat -> mov %.4f'
                  % (config.GENOTYPE_TO_LAYER[genotype],
                     subset[STAT_TO_STAT].mean(), subset[STAT_TO_MOV].mean()))

        unity = np.linspace(0, 0.2, 100)
        ax.plot(unity, unity, linestyle='--', color='gray')

        ax.set_xlabel(r'Stat $\rightarrow$ Stat EV ', size=11)
        ax.set_ylabel(r'Stat $\rightarrow$ Mov EV', size=11)

    if save:
        config.save_fig(fig, name='figure_s9d_ev_unity_scatter',
                        subfolder='figure_s9')

    return fig


def plot_panel_e(session_df, save=True):
    """Panel E: the change in explained variance on movement trials."""
    values = {genotype: session_df.loc[session_df['genotype'] == genotype]
                                  [DELTA_EV].values
              for genotype in ['camkii', 'rbp4']}

    _, layer_p = sstats.ranksums(values['camkii'], values['rbp4'])
    print('Figure S9E: layer difference rank sum p = %.4f' % layer_p)

    against_zero = {}
    for genotype in ['camkii', 'rbp4']:
        _, p_val = sstats.ttest_1samp(values[genotype], 0)
        against_zero[genotype] = p_val
        print('  %s: %.5f +/- %.5f over %d sessions, differs from 0 with '
              'p = %.4f'
              % (config.GENOTYPE_TO_LAYER[genotype],
                 np.mean(values[genotype]),
                 np.std(values[genotype]) / np.sqrt(len(values[genotype])),
                 len(values[genotype]), p_val))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        plt.rcParams['svg.fonttype'] = 'none'

        fig, ax = plt.subplots()
        fig.set_size_inches(2, 3)

        # Positions are jittered only for the faint per-session dots; the mean
        # and its error bar sit on the category position itself
        rng = np.random.default_rng(0)
        for position, genotype in enumerate(['camkii', 'rbp4']):
            layer_values = values[genotype]
            color = config.GENOTYPE_COLORS[genotype]
            mean = np.mean(layer_values)
            sem = np.std(layer_values) / np.sqrt(len(layer_values))

            ax.scatter(position, mean, color=color)
            ax.plot([position, position], [mean - sem, mean + sem], color=color)
            ax.scatter(rng.normal(position, 0.02, len(layer_values)),
                       layer_values, color=color, alpha=0.1, lw=0)

            # A bracket from zero to the mean, annotated with the one-sample
            # test of that layer against no change
            bracket_x = position + 0.25
            ax.plot([bracket_x, bracket_x], [0, mean], color=color)
            ax.plot([bracket_x - 0.05, bracket_x], [0, 0], color=color)
            ax.plot([bracket_x - 0.05, bracket_x], [mean, mean], color=color)
            ax.text(bracket_x + 0.05, mean / 2,
                    plot_utils.p_val_to_stars(against_zero[genotype]),
                    color=color, va='center')

        ax.axhline(0, linestyle='--', color='gray', alpha=0.3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['L2/3', 'L5'], size=11)
        ax.set_xlim([-0.5, 1.5])

        plot_utils.add_significance_bracket(
            ax, layer_p, bracket_pos=0.034, group_pos=(0, 1),
            tick_length=0.006, text_offset=0.001, orientation='vertical')

        ax.set_ylabel(r'Stationary $\rightarrow$ Movement $\Delta$ EV', size=11)

    if save:
        config.save_fig(fig, name='figure_s9e_stat_to_mov_delta_ev',
                        subfolder='figure_s9')

    return fig


def main():
    plot_panel_a(load_raster_examples())
    plot_panel_b(load_model_comparison())
    plot_panel_c()
    session_df = load_state_split()
    plot_panel_d(session_df)
    plot_panel_e(session_df)


if __name__ == '__main__':
    main()
