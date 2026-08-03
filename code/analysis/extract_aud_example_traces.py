"""
Build the intermediates behind Figure S5A-C and S5F-G: the example sound,
movement and neural traces of each rig.

The figure puts three rigs side by side -- the electrophysiology rig, the
two-photon rig, and a test rig where the microscope's background noise is played
over the sound deliberately -- and for each one draws the sound that was played,
the movement it evoked, and (for the first two) the population response.  The
inputs are large: a 400 MB recording of the microscope's background noise, two
2-photon datasets of 0.4 and 1 GB on the lab server, and a 1.5 GB face video
dataset.  Everything the panels draw is a handful of small arrays.

This script writes those, four files in all:

``sound_envelopes.npz``
    The sound as played (panel A), and the same sound with the microscope's
    background noise added (panels B and C).
``ephys_example.npz``
    The trial-averaged motion energy of the example Neuropixels recording
    (panel A) and its L2/3 and L5 population rasters (panel F), cells already
    sorted by their mean response.
``twop_example.npz``
    The trial-averaged movement of the two example two-photon sessions
    (panel B) and their population rasters (panel G).
``background_example.npz``
    The trial-averaged movement of the test-rig session with and without the
    background sound (panel C).

Like the other scripts here it reads data that is not part of the published
dataset; its output is.

Note on the sound indices.  The three parts of the figure do not agree on which
sound they show.  The waveform is the second of the eight processed audio files,
`processed_aud_0.flac`; the two-photon movement trace is index 1 of the sound
axis, which is that same sound; but the two-photon rasters select `audio == 1`,
the next one along, and the electrophysiology panels use index 2 of a twelve-
sound axis that is a different stimulus set altogether.  The legend describes
all of them as the same sound.  This script reproduces the published choice
rather than guessing at a correction; the indices are constants below.

Inputs
------
filmworld-videos/audio-8-processed/*.flac
    The eight processed sounds, sorted by name.
filmworld-videos/background-sounds/wheelScannerBackground.mat
    A recording of the two-photon rig's background noise.
neuropixel-filmworld/aud-vid-components/<exp>_aud_vid_components.npz
    The sound-driven component of each unit's response, per repeat.
neuropixel-filmworld/movement-aud-vid-components/<exp>_motion_aud_vid_components.npz
    The same decomposition applied to the motion energy.
neuropixelsFilmworldData/<exp>_depth.npy
    Each unit's depth relative to the layer 4 boundary.
motion-stim-components/v3/<session>_motion_pc_0_aud_and_vid_components.npz
    The sound-driven component of the first movement dimension, per repeat.
<subjects>/<session>/<session>_roi_pixel_use_coord_aligned_combined_plane.nc
    The two-photon activity aligned to stimulus onset, on the lab server.
<subjects>/<date>_<num>_<subject>_<fov>_aligned_face.nc
    The face video of the background-sound session, aligned to stimulus onset.

Usage
-----
    python code/analysis/extract_aud_example_traces.py --dry-run
    python code/analysis/extract_aud_example_traces.py
"""

import argparse
import glob
import os
import sys

import numpy as np
import scipy.io as spio
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_ANALYSIS_ROOT', '/home/timothysit/filmworld-analysis')
DEFAULT_VIDEO_ROOT = os.environ.get(
    'LAYER_DIFF_VIDEO_ROOT', '/home/timothysit/filmworld-videos')
DEFAULT_NPX_ROOT = os.environ.get(
    'LAYER_DIFF_NPX_ROOT', '/home/timothysit/neuropixelsFilmworldData')
DEFAULT_LOCAL_SUBJECTS = os.environ.get(
    'LAYER_DIFF_LOCAL_SUBJECTS', '/home/timothysit/subjects')

# The two-photon sessions live on two different lab servers, reached through the
# gvfs mounts the acquisition machine already has.
SERVER_MOUNTS = {
    'znas': '/run/user/1000/gvfs/smb-share:server=znas.local,share=subjects',
    'zinu': '/run/user/1000/gvfs/smb-share:server=zinu.local,share=subjects',
}

OUTPUT_FOLDER = 'example-aud-response'

# --------------------------------------------------------------------------- #
# Sound envelopes (panels A, B, C)
# --------------------------------------------------------------------------- #
# Which of the eight sorted audio files the waveform is drawn from
AUDIO_FILE_INDEX = 1

# Each file holds four seconds of sound; the traces are padded with a second of
# silence before onset, at the resolution below.
SOUND_DURATION = 4
PRE_ONSET_PAD_SAMPLES = 100
PRE_ONSET_PAD_START = -0.985

# The recorded background noise is centred and scaled to the level it sits at
# under the microscope
BACKGROUND_SCALE = 0.2

# --------------------------------------------------------------------------- #
# Electrophysiology example (panels A, F)
# --------------------------------------------------------------------------- #
EPHYS_EXAMPLE = 'AL032_2020-03-05'

# Index along the twelve-sound axis of the electrophysiology decomposition
EPHYS_SOUND_INDEX = 2

# Depth relative to the layer 4 boundary, as everywhere else in the ephys panels
EPHYS_L23_MAX_DEPTH = 0
EPHYS_L5_MIN_DEPTH = 190

# The motion energy is the first of the movement dimensions
EPHYS_MOTION_DIMENSION = 0

# --------------------------------------------------------------------------- #
# Two-photon examples (panels B, G)
# --------------------------------------------------------------------------- #
TWOP_EXAMPLES = [
    dict(genotype='camkii', subject='TS035', exp_date='2023-06-10', exp_num='5',
         plane_to_use=6, server='znas'),
    dict(genotype='rbp4', subject='TS020', exp_date='2022-07-04', exp_num='3',
         plane_to_use=8, server='zinu'),
]

# Index along the eight-sound axis of the movement decomposition
TWOP_MOTION_SOUND_INDEX = 1

# Trials selected for the rasters: this sound, and no video alongside it
TWOP_RASTER_AUDIO = 1
TWOP_RASTER_NO_VIDEO = -1

# The movement decomposition is stored over this window, at this resolution
TWOP_MOTION_WINDOW = (-1, 4)
TWOP_MOTION_SAMPLES = 181

# --------------------------------------------------------------------------- #
# Background-sound experiment (panel C)
# --------------------------------------------------------------------------- #
BACKGROUND_EXAMPLE = dict(subject='TS029', exp_date='2023-03-13', exp_num='1',
                          fov='eyeCam')

# Which sound of the background-sound experiment the panel draws
BACKGROUND_AUDIO = 0

# The panel draws the first movement dimension of the first face-video region
BACKGROUND_ROI_INDEX = 0
BACKGROUND_SVD_DIMENSION = 0


def load_sound_envelopes(video_root):
    """The played sound, and the same sound under the microscope's noise."""
    import soundfile as sf

    audio_files = np.sort(glob.glob(os.path.join(
        video_root, 'audio-8-processed', '*.flac')))
    if len(audio_files) == 0:
        raise FileNotFoundError(
            'No .flac files in %s' % os.path.join(video_root, 'audio-8-processed'))

    audio_data, _ = sf.read(audio_files[AUDIO_FILE_INDEX])
    sound = np.concatenate([np.zeros(PRE_ONSET_PAD_SAMPLES), audio_data[:, 0]])

    # The trace is laid back out over a full second of silence plus the four
    # seconds of sound, on a grid a quarter longer than the samples it holds --
    # so the sound occupies the four fifths of the window after onset.
    n_samples = len(sound) + int(len(sound) / 4)
    time = np.linspace(-1, SOUND_DURATION, n_samples)

    post_onset = np.where(time > 0)[0]
    trace = np.zeros(n_samples)
    trace[post_onset] = sound[0:len(post_onset)]

    background = spio.loadmat(os.path.join(
        video_root, 'background-sounds',
        'wheelScannerBackground.mat'))['wheel_scanner_background'].flatten()
    background = (background - np.mean(background)) * BACKGROUND_SCALE

    return dict(time=time, sound=trace,
                sound_with_background=trace + background[0:n_samples])


def zscore_to_prestim(component, psth_time):
    """z-score each repeat/unit/sound trace against its own pre-stimulus period."""
    pre_stim = np.where(psth_time < 0)[0]
    baseline = component[:, :, :, pre_stim]
    mean = np.expand_dims(np.mean(baseline, axis=3), axis=3)
    std = np.expand_dims(np.std(baseline, axis=3), axis=3)
    return (component - mean) / std


def load_ephys_example(source, npx_root):
    """Trial-averaged motion energy and the two layer rasters of one recording."""
    neural = np.load(os.path.join(
        source, 'neuropixel-filmworld', 'aud-vid-components',
        '%s_aud_vid_components.npz' % EPHYS_EXAMPLE))
    psth_time = neural['psth_time']
    component = zscore_to_prestim(neural['aud_component_per_repeat'], psth_time)

    depth = np.load(os.path.join(
        npx_root, '%s_depth.npy' % EPHYS_EXAMPLE)).flatten()
    layer_index = dict(
        l23=np.where(depth < EPHYS_L23_MAX_DEPTH)[0],
        l5=np.where(depth > EPHYS_L5_MIN_DEPTH)[0],
    )

    rasters = {}
    for layer, index in layer_index.items():
        raster = np.mean(component[:, index, EPHYS_SOUND_INDEX, :], axis=0)
        # Cells are drawn strongest response first
        order = np.argsort(np.mean(raster, axis=1))[::-1]
        rasters['%s_raster' % layer] = raster[order, :]

    motion = np.load(os.path.join(
        source, 'neuropixel-filmworld', 'movement-aud-vid-components',
        '%s_motion_aud_vid_components.npz' % EPHYS_EXAMPLE))
    motion_trace = np.mean(
        motion['aud_component_per_repeat'][:, EPHYS_MOTION_DIMENSION,
                                           EPHYS_SOUND_INDEX, :], axis=0)

    return dict(exp_id=EPHYS_EXAMPLE, psth_time=psth_time,
                motion_trace=motion_trace, **rasters)


def twop_session_folder(example):
    mount = SERVER_MOUNTS[example['server']]
    return os.path.join(mount, example['subject'], example['exp_date'],
                        example['exp_num'])


def load_twop_example(source):
    """Trial-averaged movement and population raster of each example session."""
    out = dict(motion_time=np.linspace(*TWOP_MOTION_WINDOW, TWOP_MOTION_SAMPLES))

    for example in TWOP_EXAMPLES:
        exp_id = '%s_%s_%s' % (example['subject'], example['exp_date'],
                               example['exp_num'])
        layer = 'l23' if example['genotype'] == 'camkii' else 'l5'

        motion = np.load(os.path.join(
            source, 'motion-stim-components', 'v3',
            '%s_motion_pc_0_aud_and_vid_components.npz' % exp_id))
        # Average over repeats, then take the first movement dimension
        trace = np.mean(motion['aud_component_per_repeat'],
                        axis=0)[0, TWOP_MOTION_SOUND_INDEX, :]
        out['%s_motion_trace' % layer] = (
            (trace - np.mean(trace)) / np.std(trace))

        path = os.path.join(
            twop_session_folder(example),
            '%s_roi_pixel_use_coord_aligned_combined_plane.nc' % exp_id)
        if not os.path.exists(path):
            raise FileNotFoundError(
                'Missing %s\nThe two-photon sessions are on the lab server; '
                'check that the share is mounted.' % path)

        with xr.open_dataset(path) as ds:
            plane_ds = ds.where(ds['Plane'] == example['plane_to_use'], drop=True)
            trials = ((plane_ds['audio'] == TWOP_RASTER_AUDIO)
                      & (plane_ds['video'] == TWOP_RASTER_NO_VIDEO))
            raster = plane_ds.where(trials, drop=True)['zScoredRawSignal']
            out['%s_raster' % layer] = raster.mean('Trial').values
            out['neural_time'] = plane_ds['interpolatedTime'].values

        out['%s_exp_id' % layer] = exp_id

    return out


def load_background_example(local_subjects):
    """Trial-averaged movement with and without the simulated background noise."""
    path = os.path.join(local_subjects, '%s_%s_%s_%s_aligned_face.nc' % (
        BACKGROUND_EXAMPLE['exp_date'], BACKGROUND_EXAMPLE['exp_num'],
        BACKGROUND_EXAMPLE['subject'], BACKGROUND_EXAMPLE['fov']))
    if not os.path.exists(path):
        raise FileNotFoundError('Missing %s' % path)

    with xr.open_dataset(path) as ds:
        peri_event_time = ds['PeriEventTime'].mean('Trial').values
        pre_stim = np.where(peri_event_time < 0)[0]

        traces = {}
        for name, flag in [('no_background', 0), ('background', 1)]:
            subset = ds.where((ds['background'] == flag)
                              & (ds['audio'] == BACKGROUND_AUDIO), drop=True)
            activity = subset['motion_svd'].isel(
                ROI=BACKGROUND_ROI_INDEX).values[:, :, BACKGROUND_SVD_DIMENSION]
            mean_trace = np.mean(activity, axis=0)
            # Centred on the pre-stimulus mean, scaled by the spread of the
            # whole trace rather than of the baseline alone
            traces[name] = ((mean_trace - np.mean(mean_trace[pre_stim]))
                            / np.std(mean_trace))

    return dict(exp_id='%s_%s_%s' % (BACKGROUND_EXAMPLE['subject'],
                                     BACKGROUND_EXAMPLE['exp_date'],
                                     BACKGROUND_EXAMPLE['exp_num']),
                peri_event_time=peri_event_time,
                no_background_mean=traces['no_background'],
                background_mean=traces['background'])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='analysis output tree (default: %(default)s)')
    parser.add_argument('--video-root', default=DEFAULT_VIDEO_ROOT,
                        help='stimulus audio and video (default: %(default)s)')
    parser.add_argument('--npx-root', default=DEFAULT_NPX_ROOT,
                        help='Neuropixels metadata (default: %(default)s)')
    parser.add_argument('--local-subjects', default=DEFAULT_LOCAL_SUBJECTS,
                        help='local face datasets (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the output (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    outputs = {
        'sound_envelopes.npz': lambda: load_sound_envelopes(args.video_root),
        'ephys_example.npz': lambda: load_ephys_example(args.source, args.npx_root),
        'twop_example.npz': lambda: load_twop_example(args.source),
        'background_example.npz': lambda: load_background_example(args.local_subjects),
    }

    if args.dry_run:
        for name in outputs:
            print('  would write %s' % os.path.join(args.dest, name))
        return

    os.makedirs(args.dest, exist_ok=True)
    for name, build in outputs.items():
        data = build()
        path = os.path.join(args.dest, name)
        np.savez_compressed(path, **data)
        print('  wrote %s (%.2f MB)' % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
