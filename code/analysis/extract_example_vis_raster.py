"""
Build the intermediates behind Figure 4A-C from the raw recordings.

Unlike the other panels, Figure 4A-C is drawn from whole-recording activity
rather than from a summary table, so it needs a step that reduces the raw
session files to something small enough to publish.  This script writes one npz
per example session holding just the window of activity that the rasters show
and the trial-averaged responses that the example traces are drawn from.

It is the only script in this repository that reads the raw recordings, which
are not part of the published dataset.  Its outputs are, so it does not need to
be re-run to reproduce the figure.

Inputs, per session, from the raw recording folder
--------------------------------------------------
*roi_pixel_combined_plane.nc
    Continuous activity over the whole recording, one row per ROI.
*roi_pixel_aligned_combined_plane.nc
    The same activity cut into trials and aligned to stimulus onset, carrying
    the video and audio identity of each trial.
*trial_info_processed.csv
    Stimulus onset times, used to mark when videos were playing.
*face.nc
    Videographic motion energy.

Usage
-----
    python code/analysis/extract_example_vis_raster.py --dry-run
    python code/analysis/extract_example_vis_raster.py

The raw recordings live on an smb share; point --source at wherever it is
mounted, or set LAYER_DIFF_RAW.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plotting import config  # noqa: E402


DEFAULT_SOURCE = os.environ.get(
    'LAYER_DIFF_RAW',
    '/run/user/1000/gvfs/smb-share:server=znas.local,share=subjects')

OUTPUT_FOLDER = 'example-vis-raster'

# Seconds of recording drawn in the rasters of Figure 4A and 4B
RASTER_WINDOW = (350, 450)

# Videos are four seconds long; the onset trace marks that span after each onset
VIDEO_DURATION = 4

# Motion energy is expressed relative to its mean over this window before each
# stimulus onset
PRE_STIM_BASELINE = (-2, -0.1)

# Samples used for the video-onset trace, which is drawn at finer resolution
# than the imaging so that the bars have sharp edges
ONSET_TRACE_SAMPLES = 10000

EXAMPLES = [
    dict(subject='TS034', exp_date='2023-05-21', exp_num='4', genotype='rbp4',
         starting_depth_rel_surface=180, plane_spacing=30, num_imaging_planes=12),
    dict(subject='TS035', exp_date='2023-06-10', exp_num='5', genotype='camkii',
         starting_depth_rel_surface=0, plane_spacing=30, num_imaging_planes=12),
]


def find_one(folder, pattern, exclude=()):
    """The single file in ``folder`` matching ``pattern``."""
    paths = [p for p in glob.glob(os.path.join(folder, pattern))
             if not any(word in os.path.basename(p) for word in exclude)]
    if len(paths) != 1:
        raise FileNotFoundError(
            'Expected exactly one %s in %s, found %d'
            % (pattern, folder, len(paths)))
    return paths[0]


def planes_in_layer(example):
    """
    Imaging planes whose depth falls in the soma window of this mouse line.

    Plane 0 is the flyback plane and is always excluded.
    """
    depths = (example['starting_depth_rel_surface']
              + np.arange(example['num_imaging_planes']) * example['plane_spacing'])
    depth_min, depth_max = config.LAYER_DEPTH_RANGE[example['genotype']]
    planes = np.where((depths >= depth_min) & (depths <= depth_max))[0]
    return planes[planes != 0]


def video_onset_trace(recording_time, stim_on_times, has_video):
    """
    A 0/1 trace over the recording marking when a video was on screen.

    Sampled independently of the imaging clock so that the bars drawn from it
    have sharp edges at the true onset and offset times.
    """
    time = np.linspace(recording_time[0], recording_time[-1], ONSET_TRACE_SAMPLES)
    trace = np.zeros(ONSET_TRACE_SAMPLES)
    for onset in stim_on_times[has_video]:
        trace[(time >= onset) & (time <= onset + VIDEO_DURATION)] = 1
    return time, trace


def motion_energy_baseline(motion_energy, motion_time, stim_on_times, window):
    """
    Mean motion energy over the pre-stimulus periods of the drawn window.

    Panel A and B express motion energy as a multiple of this, which is what
    their '2x mean' scale bar refers to.
    """
    in_window = stim_on_times[(stim_on_times >= window[0])
                              & (stim_on_times <= window[1])]
    pre_stim = [
        motion_energy[(motion_time >= onset + PRE_STIM_BASELINE[0])
                      & (motion_time <= onset + PRE_STIM_BASELINE[1])]
        for onset in in_window]
    return float(np.mean(np.concatenate(pre_stim)))


def extract_session(example, source, window=RASTER_WINDOW):
    """Reduce one raw session to the arrays that Figure 4A-C draws."""
    folder = os.path.join(source, example['subject'], example['exp_date'],
                          example['exp_num'])
    print('Reading %s' % folder)

    planes = planes_in_layer(example)
    print('  planes %s (%s somata)'
          % (', '.join(str(p) for p in planes),
             config.GENOTYPE_TO_LAYER[example['genotype']]))

    # Continuous activity, for the raster
    combined = xr.open_dataset(
        find_one(folder, '*roi_pixel_combine*.nc', exclude=('use_coord',)))
    combined = combined.isel(Cell=np.isin(combined['Plane'], planes))

    recording_time = combined['interpolatedTime'].values
    in_window = ((recording_time >= window[0]) & (recording_time <= window[1]))
    raster_activity = combined['zScoredRawSignal'].values[:, in_window]
    print('  raster: %d cells x %d time bins'
          % raster_activity.shape)

    # Trial-aligned activity, for the example traces
    aligned = xr.open_dataset(
        find_one(folder, '*roi_pixel_aligned_combine*.nc',
                 exclude=('use_coord',)))
    aligned = aligned.isel(Cell=np.isin(aligned['Plane'], planes))

    # Each cell's response as a fraction of its own pre-stimulus baseline, which
    # is the 'relative to baseline' quantity the figure reports
    psth_time = aligned['interpolatedTime'].values
    pre_stim_mean = aligned['rawSignal'].where(
        aligned['interpolatedTime'] < 0, drop=True).mean(
            ['Trial', 'interpolatedTime']).values.reshape(-1, 1)
    activity_rel_pre_stim = (
        (aligned['rawSignal'] - np.expand_dims(pre_stim_mean, axis=-1))
        / np.expand_dims(pre_stim_mean, axis=-1))

    # Averaged over the trials that had a video on screen
    vid_component = activity_rel_pre_stim.where(
        aligned['video'] != -1).mean('Trial').values
    print('  trial average: %d cells x %d time bins' % vid_component.shape)

    trial_info = pd.read_csv(find_one(folder, '*trial_info_processed*.csv'))
    stim_on_times = trial_info['stimOnTime'].values
    has_video = aligned['video'].values != -1
    onset_time, onset_trace = video_onset_trace(
        recording_time, stim_on_times, has_video)
    onset_in_window = ((onset_time >= window[0]) & (onset_time <= window[1]))

    face = xr.open_dataset(
        find_one(folder, '*face*.nc', exclude=('aligned',)))
    motion_energy = face.isel(ROI=0)['motion_energy'].values
    motion_time = face['Time'].values
    motion_in_window = ((motion_time >= window[0]) & (motion_time <= window[1]))

    return dict(
        subject=example['subject'],
        exp_date=example['exp_date'],
        exp_num=example['exp_num'],
        genotype=example['genotype'],
        window=np.array(window),
        raster_time=recording_time[in_window],
        raster_activity=raster_activity,
        video_onset_time=onset_time[onset_in_window],
        video_onset=onset_trace[onset_in_window],
        motion_energy_time=motion_time[motion_in_window],
        motion_energy=motion_energy[motion_in_window],
        motion_energy_baseline=motion_energy_baseline(
            motion_energy, motion_time, stim_on_times, window),
        psth_time=psth_time,
        vid_component=vid_component,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help='raw recording tree (default: %(default)s)')
    parser.add_argument('--dest', default=config.data_path(OUTPUT_FOLDER),
                        help='where to write the npz files (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true',
                        help='read and report, but do not write')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    for example in EXAMPLES:
        session = extract_session(example, args.source)
        name = '%s_%s_%s_%s_vis_raster.npz' % (
            example['genotype'], example['subject'], example['exp_date'],
            example['exp_num'])
        path = os.path.join(args.dest, name)
        if args.dry_run:
            print('  would write %s' % path)
            continue
        np.savez_compressed(path, **session)
        print('  wrote %s (%.1f MB)'
              % (path, os.path.getsize(path) / 1e6))


if __name__ == '__main__':
    main()
