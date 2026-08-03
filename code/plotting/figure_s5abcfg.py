"""
Figure S5A-C and S5F-G: the sound, the movement it evokes, and the response.

One column per rig, drawn on a shared time axis so that the movement and the
neural response can be read against the sound that caused them.

(A) Top: the envelope of one sound as it is played in the electrophysiology rig.
    Bottom: the motion energy it evokes, averaged over trials of one recording.
(B) The same sound as it reaches the animal under the two-photon microscope,
    with the rig's background noise on top of it, and the movement it evokes in
    one camkii and one rbp4 session.  Both traces are flat: the background noise
    masks the sound, so there is no startle.
(C) The test rig, where that background noise is played deliberately.  The black
    trace is the movement without it and the gray trace with it, from the same
    session -- which is the control showing that the background noise is what
    removes the startle, not the rig.
(F) Population rasters of the example Neuropixels recording, L2/3 above L5, for
    the sound of (A).  Cells are sorted by their mean response.
(G) The same for the two example two-photon sessions, aligned to (B).

Everything on this figure is drawn from four small arrays written by
``code/analysis/extract_aud_example_traces.py``; the raw inputs are the lab
server's imaging datasets, a 1.5 GB face video and a 400 MB recording of the
microscope's background noise.

Note on the sound indices.  The three columns do not agree on which sound they
show: the waveform and the two-photon movement trace are the same sound, but the
two-photon rasters select the next one along, and the electrophysiology panels
index a twelve-sound axis belonging to a different stimulus set.  The legend
describes all of them as the same sound.  This reproduces the published choice;
see the note in the extraction script.

Inputs
------
example-aud-response/sound_envelopes.npz
    The played sound, and the same sound with the microscope's noise added.
example-aud-response/ephys_example.npz
    Trial-averaged motion energy and the two layer rasters of one Neuropixels
    recording, cells already sorted.
example-aud-response/twop_example.npz
    Trial-averaged movement and population raster of each example two-photon
    session.
example-aud-response/background_example.npz
    Trial-averaged movement of the test-rig session, with and without the
    background sound.

Usage
-----
    python -m plotting.figure_s5abcfg
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import sciplotlib.style as splstyle

from . import config


DATA_FOLDER = config.data_path('example-aud-response')

# Colour range of the rasters, in units of the z-scored activity
ACTIVITY_RANGE = [-2, 2]

# Window every column is drawn over
TIME_LIM = [-0.5, 3.8]

# Value range of the movement row, which also sets where the scale bars sit
MOTION_LIM = [-5, 8]

COLUMN_TITLES = ['Ephys rig', '2P rig', 'Simulated background noise']


def load_example_traces():
    """The four arrays files the panels draw, as one dict of dicts."""
    data = {}
    for name in ['sound_envelopes', 'ephys_example', 'twop_example',
                 'background_example']:
        path = os.path.join(DATA_FOLDER, '%s.npz' % name)
        if not os.path.exists(path):
            raise FileNotFoundError(
                '%s not found.\nRun code/analysis/extract_aud_example_traces.py, '
                'or unpack the published data into %s.'
                % (path, config.DATA_ROOT))
        with np.load(path, allow_pickle=True) as npz:
            data[name] = {key: npz[key] for key in npz.files}
    return data


def plot_sound_row(axs, envelopes):
    """The sound envelope above each column."""
    axs[0].plot(envelopes['time'], envelopes['sound'], color='black', lw=1)
    for ax in axs[1:]:
        ax.plot(envelopes['time'], envelopes['sound_with_background'],
                color='gray', lw=1)


def plot_motion_row(axs, ephys, twop, background):
    """The trial-averaged movement of each rig."""
    axs[0].plot(ephys['psth_time'], ephys['motion_trace'], color='black')

    for layer in ['l23', 'l5']:
        axs[1].plot(twop['motion_time'], twop['%s_motion_trace' % layer],
                    color='gray')

    # The test rig draws both conditions on one axis, without background in
    # black and with it in gray
    drawn = np.where(background['peri_event_time'] <= TIME_LIM[1])[0]
    for key, color in [('no_background_mean', 'black'), ('background_mean', 'gray')]:
        axs[2].plot(background['peri_event_time'][drawn], background[key][drawn],
                    color=color, lw=1.25)

    # Sound onset
    for ax in axs:
        ax.plot([0, 0], [-2, 5], linestyle='--', color='gray', lw=1, zorder=-3)


def plot_raster_rows(axs_l23, axs_l5, ephys, twop):
    """The two layer rasters of each recording modality."""
    image = None
    for col, (data, time_key) in enumerate([(ephys, 'psth_time'),
                                            (twop, 'neural_time')]):
        time = data[time_key]
        for ax, layer in [(axs_l23[col], 'l23'), (axs_l5[col], 'l5')]:
            raster = data['%s_raster' % layer]
            image = ax.imshow(
                raster,
                extent=[time[0], time[-1], 1, raster.shape[0]],
                vmin=ACTIVITY_RANGE[0], vmax=ACTIVITY_RANGE[1],
                cmap='bwr', aspect='auto',
            )

    axs_l23[0].set_ylabel('Layer 2/3', color=config.GENOTYPE_COLORS['camkii'],
                          size=11)
    axs_l5[0].set_ylabel('Layer 5', color=config.GENOTYPE_COLORS['rbp4'],
                         size=11)
    return image


def plot_panels(data, save=True):
    envelopes = data['sound_envelopes']
    ephys = data['ephys_example']
    twop = data['twop_example']
    background = data['background_example']

    print('Figure S5A-C, F-G')
    print('  ephys example      %s  (%d L2/3 units, %d L5 units)'
          % (ephys['exp_id'], ephys['l23_raster'].shape[0],
             ephys['l5_raster'].shape[0]))
    print('  two-photon L2/3    %s  (%d cells)'
          % (twop['l23_exp_id'], twop['l23_raster'].shape[0]))
    print('  two-photon L5      %s  (%d cells)'
          % (twop['l5_exp_id'], twop['l5_raster'].shape[0]))
    print('  background example %s' % background['exp_id'])

    with plt.style.context(splstyle.get_style('nature-reviews')):
        fig, axs = plt.subplots(4, 3)
        fig.set_size_inches(9, 7.5)

        plot_sound_row(axs[0, :], envelopes)
        plot_motion_row(axs[1, :], ephys, twop, background)
        image = plot_raster_rows(axs[2, :], axs[3, :], ephys, twop)

        # The test rig has no neural recording, so its two lower cells are empty
        for ax in [axs[2, 2], axs[3, 2]]:
            for side in ['left', 'bottom']:
                ax.spines[side].set_visible(False)

        # Every column shares the time axis of the movement row, and the three
        # movement axes share their value range
        axs[1, 0].set_xlim(TIME_LIM)
        axs[1, 0].set_ylim(MOTION_LIM)
        for row in range(4):
            for col in range(3):
                if (row, col) != (1, 0):
                    axs[row, col].sharex(axs[1, 0])
        for col in [1, 2]:
            axs[1, col].sharey(axs[1, 0])

        for ax in axs.flatten():
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

        # Time and motion energy scale bars, on the ephys movement axis
        axs[1, 0].plot([-0.5, -0.5], [-4, -2], color='black', clip_on=False)
        axs[1, 0].plot([-0.5, 0.5], [-4, -4], color='black')
        axs[1, 0].text(-0.25, -4.2, '1 s', va='top', ha='left', size=11)
        axs[1, 0].text(-0.5, -3, '2 a.u.', ha='right', va='center', size=11)
        axs[1, 0].text(-0.9, -1.5, 'Motion energy', size=11, rotation=90)

        # Cell count scale bars, 20 units for the ephys rasters and 200 for the
        # two-photon ones
        for row in [2, 3]:
            axs[row, 0].plot([-0.5, -0.5], [1, 21], color='black', lw=1.5,
                             clip_on=False)
            axs[row, 1].plot([-0.5, -0.5], [1, 201], color='black', lw=1.5,
                             clip_on=False)
        fig.text(0.1, 0.3, '20 cells', size=11, color='black', rotation=90)
        fig.text(0.375, 0.3, '200 cells', size=11, color='black', rotation=90)

        cbar_ax = fig.add_axes([0.65, 0.15, 0.02, 0.3])
        cbar = fig.colorbar(image, cbar_ax)
        cbar.outline.set_visible(False)
        cbar_ax.tick_params(length=0)
        cbar.set_ticks([ACTIVITY_RANGE[0], 0, ACTIVITY_RANGE[1]])
        cbar.set_label('Activity (z-scored)', size=11)

        for ax, title in zip(axs[0, :], COLUMN_TITLES):
            ax.set_title(title, size=11)

        # The two two-photon movement traces, labelled where each one sits
        axs[1, 1].text(-0.5, 3, 'Camkii', color='gray')
        axs[1, 1].text(-0.5, -6, 'Rbp4', color='gray')

    if save:
        config.save_fig(fig, name='figure_s5abcfg_example_sound_and_response',
                        subfolder='figure_s5')

    return fig, axs


def main():
    plot_panels(load_example_traces())


if __name__ == '__main__':
    main()
