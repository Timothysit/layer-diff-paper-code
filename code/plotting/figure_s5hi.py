"""
Figure S5H-I: how reliable the sound-evoked neural response is, by layer.

A cell that is genuinely driven by a sound should respond the same way each time
the sound is repeated, so the response is quantified as its split-half
reliability: the correlation between the response averaged over one half of the
repeats and the response averaged over the other half.  Each dot is one
recording.

(H) Neuropixels recordings.  Sound responses are more reliable in L5 than in
    L2/3, which is what the movement correlates of Figure 1 predict: sounds
    startle the animal in the electrophysiology rig, and movement drives L5 more
    strongly.
(I) Two-photon recordings.  The layers do not differ, and both sit near zero --
    in the imaging rig the microscope's background noise stops the sounds
    evoking a startle at all (panels B and D), so there is little movement for
    the neural response to inherit.

Unlike the main-figure boxplots, these two are drawn with L2/3 at category
position 0 and L5 at position 1, without the axis flip, which is how the
published panels read.

Note on the two-photon extraction.  Panel I is drawn from
`single-roi-pixel-zScoredRawSignal-aud-vid-corr`, the extraction *without*
`use_coord`, whereas the movement panels (1C-D and onwards) read the `use_coord`
folder.  The two disagree: use_coord gives p = 0.0719 rather than p = 0.0532
here.  Both are above 0.05, so the panel's 'ns' is unaffected, but the folder
matters for the exact number and the published panel used this one.

Note on the reported N.  The legend of panel I quotes N = 5 mice per layer,
which is true of the mice, but the test is run across recordings: 5 in L2/3 and
9 in L5, the latter from those same 5 rbp4 mice.  Panel H does group by mouse,
giving the 5 and 7 its legend quotes.

Inputs
------
neuropixel-filmworld/aud_vid_corr_original_smoothing.csv
    One row per unit per modality; the `aud` rows carry the sound response
    reliability (`corr`) and the unit's depth relative to the layer 4 boundary.
neuropixel-filmworld/npx_filmworld_waveform_stat.csv
    Spike waveform statistics of the same units in the same row order, used to
    drop narrow-spiking (putative inhibitory) units.
single-roi-pixel-zScoredRawSignal-aud-vid-corr/*.csv
    One csv per session, one row per ROI: sound response reliability
    (`aud_corr`) and depth below the cortical surface.
single-roi-noise-level/*roi-pixel_noise_level.csv
    Per-ROI imaging noise level, used to exclude poorly-imaged cells.

Usage
-----
    python -m plotting.figure_s5hi
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sstats
import sciplotlib.style as splstyle

from . import config
from . import data_loading as dl
from . import plot_utils


NPX_AUD_CORR_CSV = config.data_path(
    'neuropixel-filmworld', 'aud_vid_corr_original_smoothing.csv')
NPX_WAVEFORM_CSV = config.data_path(
    'neuropixel-filmworld', 'npx_filmworld_waveform_stat.csv')
TWOP_AUD_CORR_FOLDER = config.data_path(
    'single-roi-pixel-zScoredRawSignal-aud-vid-corr')
TWOP_NOISE_FOLDER = config.data_path('single-roi-noise-level')

# Units narrower than this are putative interneurons and are excluded
MIN_TROUGH_TO_PEAK = 0.0004

# Depth windows relative to the layer 4 boundary, as in Figure S3.  Units
# between the two are left out.
NPX_L23_MAX_DEPTH = 0
NPX_L5_MIN_DEPTH = 190

# TS040's sound-response recording is not part of the published imaging set
TWOP_EXCLUDED_SUBJECT = 'TS040'


def load_npx_reliability():
    """Per-mouse sound response reliability from the Neuropixels recordings."""
    df = pd.read_csv(NPX_AUD_CORR_CSV)
    df = df.loc[df['modality'] == 'aud']

    # Waveform statistics are stored separately, one row per unit in the same
    # order as the `aud` rows; they are aligned positionally.
    waveform_df = pd.read_csv(NPX_WAVEFORM_CSV)
    df['trough_to_peak'] = waveform_df['trough_to_peak'].values

    df = df.dropna()
    df = df.loc[df['trough_to_peak'] > MIN_TROUGH_TO_PEAK]

    layer_23_df = df.loc[df['depth'] < NPX_L23_MAX_DEPTH].copy()
    layer_5_df = df.loc[df['depth'] > NPX_L5_MIN_DEPTH].copy()
    layer_23_df['layerType'] = 'l23'
    layer_5_df['layerType'] = 'l5'

    unit_df = pd.concat([layer_23_df, layer_5_df])
    return unit_df.groupby(['subject', 'layerType'])['corr'].mean().reset_index()


def load_twop_reliability():
    """Per-session sound response reliability from the two-photon recordings."""
    roi_df = dl.load_csv_folder(TWOP_AUD_CORR_FOLDER)
    noise_df = dl.load_noise_level_df(TWOP_NOISE_FOLDER, roi_type='roi-pixel')

    # Both tables carry one row per ROI in the same session/plane order, and the
    # noise level is assigned positionally.
    roi_df['Noise'] = noise_df['Noise'].values

    roi_df = roi_df.loc[roi_df['subject'] != TWOP_EXCLUDED_SUBJECT]
    roi_df = dl.add_genotype(roi_df)
    soma_df = dl.subset_somata_by_depth(roi_df)

    # The original bounds the noise level on both sides rather than using the
    # one-sided threshold of the movement panels.
    soma_df = soma_df.loc[
        (soma_df['Noise'] >= 0) & (soma_df['Noise'] <= config.NOISE_THRESHOLD)
    ]

    session_df = soma_df.groupby(['subject', 'exp_date'])['aud_corr'].mean().reset_index()
    return dl.add_genotype(session_df)


def plot_panel(df, group_col, group_names, metric, panel, title, save=True):
    """Draw one of the two boxplots and run the rank-sum test across recordings."""
    layer_2_3_vals = df.loc[df[group_col] == group_names[0]][metric].values
    layer_5_vals = df.loc[df[group_col] == group_names[1]][metric].values

    test_stat, p_val = sstats.ranksums(layer_2_3_vals, layer_5_vals)
    print('Figure S5%s (%s)' % (panel, title))
    print('  rank sum test p = %.4f  (%s)'
          % (p_val, plot_utils.p_val_to_stars(p_val)))
    print('  N = %d L2/3, %d L5 recordings'
          % (len(layer_2_3_vals), len(layer_5_vals)))
    print('  median reliability %.4f (L2/3), %.4f (L5)'
          % (np.median(layer_2_3_vals), np.median(layer_5_vals)))

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, ax = plt.subplots()
        fig.set_size_inches(4, 4)

        # L2/3 at position 0, L5 at position 1 -- these two panels are not
        # flipped the way the main-figure boxplots are.
        fig, ax = plot_utils.plot_boxplot(
            df=df,
            group_cond_name=group_col,
            variable_name=metric,
            box_colors=[config.GENOTYPE_COLORS['camkii'],
                        config.GENOTYPE_COLORS['rbp4']],
            group_name_order=list(group_names),
            vert_boxplot=True,
            show_outlier=False,
            fig=fig, ax=ax,
        )

        plot_utils.scatter_individual_points(
            ax,
            values_per_group=[layer_2_3_vals, layer_5_vals],
            colors=[config.GENOTYPE_COLORS['camkii'],
                    config.GENOTYPE_COLORS['rbp4']],
            group_pos=(0, 1),
            orientation='vertical',
        )

        plot_utils.add_significance_bracket(
            ax, p_val, bracket_pos=0.2, group_pos=(0, 1),
            tick_length=0.01, text_offset=0.01, orientation='vertical',
        )

        ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2])
        ax.set_ylim([-0.05, 0.22])
        ax.spines['bottom'].set_bounds([0, 1])
        ax.set_xlim([-0.25, 1.5])
        ax.set_xticklabels(['Layer 2/3', 'Layer 5'])
        ax.set_ylabel('Sound response reliability', size=11)
        ax.set_title(title, size=11)

    if save:
        config.save_fig(
            fig,
            name='figure_s5%s_sound_response_reliability' % panel.lower(),
            subfolder='figure_s5',
        )

    return fig, ax, p_val


def main():
    npx_df = load_npx_reliability()
    plot_panel(npx_df, group_col='layerType', group_names=('l23', 'l5'),
               metric='corr', panel='H', title='Ephys rig')

    twop_df = load_twop_reliability()
    plot_panel(twop_df, group_col='mouseType', group_names=('camkii', 'rbp4'),
               metric='aud_corr', panel='I', title='2p rig')


if __name__ == '__main__':
    main()
